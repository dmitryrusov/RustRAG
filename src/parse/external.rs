//! Opt-in fetching of external images with an SSRF guard.
//!
//! Markdown and DOCX can reference images by URL instead of embedding them.
//! Fetching those URLs is off by default because the URL comes from the
//! uploaded document, not from the operator. When [`ParserConfig::external_images`]
//! is enabled, every reference is resolved against a strict policy:
//!
//! - only `http`/`https`, no userinfo, a non-empty host and an explicit port
//!   (default 80/443) are accepted;
//! - the host is resolved once and **every** address must be globally routable
//!   (loopback, private, link-local, CGNAT, unique-local, unspecified,
//!   multicast, broadcast and IPv4-mapped/compatible IPv6 are rejected);
//! - the checked address is pinned with [`reqwest::ClientBuilder::resolve`], so
//!   DNS cannot rebind between the check and the connection;
//! - redirects are followed manually (at most three), each hop re-validated and
//!   re-pinned;
//! - a request times out after ten seconds and the body is streamed, aborting
//!   above [`MAX_ASSET_BYTES`];
//! - the format is sniffed from the bytes (the declared `Content-Type` is
//!   ignored) and only PNG/JPEG/GIF/WebP/BMP/TIFF are accepted.
//!
//! A rejected or failed reference becomes a plain `[image]` placeholder and a
//! [`SkippedAsset`] entry. The URL is never logged: it is attacker-controlled
//! and may carry credentials or other secrets.
//!
//! [`ParserConfig::external_images`]: super::ParserConfig::external_images

use std::collections::{HashMap, HashSet};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::time::Duration;

use once_cell::sync::Lazy;
use regex::Regex;
use tokio::net::lookup_host;

use crate::ids::md5_hex;

use super::{
    ParsedAsset, ParserConfig, SkippedAsset, MAX_ASSETS_PER_DOCUMENT, MAX_ASSET_BYTES,
    MAX_DOCUMENT_ASSET_BYTES,
};

/// In-text scheme of an unresolved external image placeholder.
pub const EXTERNAL_SCHEME: &str = "rustrag-external";

/// Redirects followed manually before giving up.
const MAX_REDIRECTS: usize = 3;
/// Timeout of one HTTP request, including the streamed body.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

static PLACEHOLDER: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?s)!\[([^\]]*)\]\(rustrag-external:([0-9a-fA-F]{32})\)").unwrap());

/// One external image reference discovered while parsing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalImage {
    /// Absolute `http`/`https` URL as written in the source.
    pub url: String,
    /// Alternative text or caption.
    pub alt: String,
}

/// SSRF policy for external image fetching.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FetchPolicy {
    allow_loopback: bool,
}

impl FetchPolicy {
    /// Allow loopback peers in addition to globally routable addresses.
    ///
    /// This exists only for the in-process mock HTTP server in the tests. It
    /// must never be enabled from configuration: it removes the most important
    /// part of the guard.
    #[doc(hidden)]
    pub fn allow_loopback_for_tests(mut self) -> Self {
        self.allow_loopback = true;
        self
    }
}

/// The MD5 hex id that a placeholder for `url` carries.
pub fn placeholder_id(url: &str) -> String {
    md5_hex(url.trim().as_bytes())
}

/// Build the `![alt](rustrag-external:<id>)` placeholder for `url`.
pub fn placeholder(alt: &str, url: &str) -> String {
    format!(
        "![{}]({EXTERNAL_SCHEME}:{})",
        alt.trim(),
        placeholder_id(url)
    )
}

/// A successfully downloaded image.
pub(crate) struct FetchedImage {
    pub(crate) bytes: Vec<u8>,
    pub(crate) mime: &'static str,
}

/// Why an external image could not be used.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FetchError {
    /// The URL is not plain `http`/`https` or is malformed.
    Url,
    /// The host resolved to an address outside the global unicast range.
    Blocked,
    /// DNS resolution failed.
    Resolve,
    /// A redirect response had no usable `Location`.
    Redirect,
    /// More than three redirects.
    TooManyRedirects,
    /// The request timed out.
    Timeout,
    /// The peer answered a non-success status.
    Status(u16),
    /// The body exceeded [`MAX_ASSET_BYTES`].
    TooLarge,
    /// The body is not one of the accepted raster formats.
    NotImage,
    /// A transport error.
    Io,
}

impl FetchError {
    /// Short, URL-free reason recorded in [`SkippedAsset::reason`].
    pub(crate) fn reason(&self) -> String {
        match self {
            Self::Url => "not a fetchable http(s) URL".into(),
            Self::Blocked => "blocked address".into(),
            Self::Resolve => "cannot resolve the host".into(),
            Self::Redirect => "invalid redirect".into(),
            Self::TooManyRedirects => "too many redirects".into(),
            Self::Timeout => "request timed out".into(),
            Self::Status(status) => format!("HTTP {status}"),
            Self::TooLarge => "image is too large".into(),
            Self::NotImage => "not an accepted image".into(),
            Self::Io => "request failed".into(),
        }
    }
}

/// Resolve collected placeholders in `text`.
///
/// When external images are disabled every placeholder becomes `[image]`
/// without any network access. Otherwise each unique URL is fetched once and
/// replaced with `![alt](rustrag-asset:<md5>)`; a failure keeps `[image]` and
/// records a [`SkippedAsset`]. The existing asset list (DOCX and `data:` bytes)
/// is extended in place and its byte budget is respected.
pub(crate) async fn resolve_images(
    text: String,
    images: Vec<ExternalImage>,
    assets: &mut Vec<ParsedAsset>,
    skipped: &mut Vec<SkippedAsset>,
    config: &ParserConfig,
) -> String {
    if images.is_empty() {
        return text;
    }

    // Deduplicate by URL while keeping first-seen order.
    let mut unique: Vec<ExternalImage> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for image in images {
        if seen.insert(image.url.clone()) {
            unique.push(image);
        }
    }

    let mut total: usize = assets.iter().map(|asset| asset.bytes.len()).sum();
    let mut existing: HashSet<String> = assets.iter().map(|asset| md5_hex(&asset.bytes)).collect();
    let mut resolved: HashMap<String, Option<String>> = HashMap::new();
    let policy = policy_for(config);

    for image in &unique {
        let placeholder = placeholder_id(&image.url);
        if !config.external_images {
            // Disabled means no fetch and no skip record: the reference is
            // simply not an image input in this configuration.
            resolved.insert(placeholder, None);
            continue;
        }
        if assets.len() >= MAX_ASSETS_PER_DOCUMENT {
            skipped.push(SkippedAsset {
                mime: "image/*".into(),
                reason: "asset count limit reached".into(),
            });
            resolved.insert(placeholder, None);
            continue;
        }
        match fetch(policy, &image.url).await {
            Ok(fetched) => {
                let id = md5_hex(&fetched.bytes);
                if !existing.contains(&id) {
                    if total.saturating_add(fetched.bytes.len()) > MAX_DOCUMENT_ASSET_BYTES {
                        skipped.push(SkippedAsset {
                            mime: "image/*".into(),
                            reason: "document asset budget exceeded".into(),
                        });
                        resolved.insert(placeholder, None);
                        continue;
                    }
                    total = total.saturating_add(fetched.bytes.len());
                    existing.insert(id.clone());
                    assets.push(ParsedAsset {
                        bytes: fetched.bytes,
                        mime: fetched.mime.to_string(),
                        file_name: format!("external.{}", extension_for_mime(fetched.mime)),
                        alt: image.alt.trim().to_string(),
                    });
                }
                resolved.insert(placeholder, Some(id));
            }
            Err(error) => {
                skipped.push(SkippedAsset {
                    mime: "image/*".into(),
                    reason: error.reason(),
                });
                resolved.insert(placeholder, None);
            }
        }
    }

    PLACEHOLDER
        .replace_all(&text, |captures: &regex::Captures<'_>| {
            let alt = captures[1].to_string();
            match resolved.get(&captures[2].to_ascii_lowercase()) {
                Some(Some(id)) => format!("![{alt}](rustrag-asset:{id})"),
                _ => "[image]".to_string(),
            }
        })
        .into_owned()
}

fn policy_for(config: &ParserConfig) -> FetchPolicy {
    let policy = FetchPolicy::default();
    #[cfg(test)]
    let policy = if config.allow_loopback {
        policy.allow_loopback_for_tests()
    } else {
        policy
    };
    let _ = config;
    policy
}

fn extension_for_mime(mime: &str) -> &'static str {
    match mime {
        "image/png" => "png",
        "image/jpeg" => "jpg",
        "image/gif" => "gif",
        "image/webp" => "webp",
        "image/bmp" => "bmp",
        "image/tiff" => "tiff",
        _ => "img",
    }
}

/// Fetch one external image under `policy`.
pub(crate) async fn fetch(policy: FetchPolicy, url: &str) -> Result<FetchedImage, FetchError> {
    let mut current = url.trim().to_string();
    for hop in 0..=MAX_REDIRECTS {
        let target = Target::parse(&current).ok_or(FetchError::Url)?;
        let addresses = resolve_target(&target, policy).await?;
        let mut builder = reqwest::Client::builder()
            .timeout(REQUEST_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none());
        if target.host.parse::<IpAddr>().is_err() {
            builder = builder.resolve(&target.host, addresses[0]);
        }
        let client = builder.build().map_err(|_| FetchError::Io)?;
        let response = match client.get(&current).send().await {
            Ok(response) => response,
            Err(error) => {
                return Err(if error.is_timeout() {
                    FetchError::Timeout
                } else {
                    FetchError::Io
                });
            }
        };
        let status = response.status();
        if status.is_redirection() {
            if hop == MAX_REDIRECTS {
                return Err(FetchError::TooManyRedirects);
            }
            let location = response
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|value| value.to_str().ok())
                .ok_or(FetchError::Redirect)?;
            current = resolve_location(&current, location).ok_or(FetchError::Redirect)?;
            continue;
        }
        if !status.is_success() {
            return Err(FetchError::Status(status.as_u16()));
        }
        let bytes = read_body(response).await?;
        let mime = sniff(&bytes).ok_or(FetchError::NotImage)?;
        return Ok(FetchedImage { bytes, mime });
    }
    Err(FetchError::TooManyRedirects)
}

async fn resolve_target(
    target: &Target,
    policy: FetchPolicy,
) -> Result<Vec<SocketAddr>, FetchError> {
    let addresses: Vec<SocketAddr> = lookup_host((target.host.as_str(), target.port))
        .await
        .map_err(|_| FetchError::Resolve)?
        .collect();
    if addresses.is_empty() {
        return Err(FetchError::Resolve);
    }
    for address in &addresses {
        if let SocketAddr::V6(v6) = address {
            if v6.scope_id() != 0 {
                return Err(FetchError::Blocked);
            }
        }
        let allowed = is_globally_routable(address.ip())
            || (policy.allow_loopback && address.ip().is_loopback());
        if !allowed {
            return Err(FetchError::Blocked);
        }
    }
    Ok(addresses)
}

async fn read_body(mut response: reqwest::Response) -> Result<Vec<u8>, FetchError> {
    let mut out = Vec::new();
    loop {
        let chunk = match response.chunk().await {
            Ok(chunk) => chunk,
            Err(error) => {
                return Err(if error.is_timeout() {
                    FetchError::Timeout
                } else {
                    FetchError::Io
                });
            }
        };
        let Some(chunk) = chunk else {
            break;
        };
        append_body(&mut out, &chunk)?;
    }
    if out.is_empty() {
        return Err(FetchError::NotImage);
    }
    Ok(out)
}

fn append_body(out: &mut Vec<u8>, chunk: &[u8]) -> Result<(), FetchError> {
    if out.len().saturating_add(chunk.len()) > MAX_ASSET_BYTES {
        return Err(FetchError::TooLarge);
    }
    out.extend_from_slice(chunk);
    Ok(())
}

/// Sniff a raster image format from its magic bytes.
pub(crate) fn sniff(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("image/jpeg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else if bytes.len() >= 14 && bytes.starts_with(b"BM") {
        Some("image/bmp")
    } else if bytes.starts_with(b"II*\0") || bytes.starts_with(b"MM\0*") {
        Some("image/tiff")
    } else {
        None
    }
}

/// True when `address` is global unicast, not a special-purpose range.
fn is_globally_routable(address: IpAddr) -> bool {
    match address {
        IpAddr::V4(v4) => is_public_v4(v4),
        IpAddr::V6(v6) => is_public_v6(v6),
    }
}

fn is_public_v4(address: Ipv4Addr) -> bool {
    let [a, b, c, _] = address.octets();
    if address.is_unspecified()
        || address.is_loopback()
        || address.is_private()
        || address.is_link_local()
        || address.is_broadcast()
        || address.is_multicast()
    {
        return false;
    }
    // 0.0.0.0/8 "this network".
    if a == 0 {
        return false;
    }
    // 100.64.0.0/10 carrier-grade NAT.
    if a == 100 && (b & 0xC0) == 64 {
        return false;
    }
    // 192.0.0.0/24 IETF protocol assignments; 192.0.2.0/24 TEST-NET-1.
    if a == 192 && b == 0 && (c == 0 || c == 2) {
        return false;
    }
    // 198.18.0.0/15 benchmarking; 198.51.100.0/24 TEST-NET-2.
    if a == 198 && (b == 18 || b == 19 || (b == 51 && c == 100)) {
        return false;
    }
    // 203.0.113.0/24 TEST-NET-3.
    if a == 203 && b == 0 && c == 113 {
        return false;
    }
    // 192.88.99.0/24 6to4 relay anycast.
    if a == 192 && b == 88 && c == 99 {
        return false;
    }
    // 240.0.0.0/4 reserved; includes the limited broadcast address.
    if a >= 240 {
        return false;
    }
    true
}

fn is_public_v6(address: Ipv6Addr) -> bool {
    if address.is_unspecified() || address.is_loopback() || address.is_multicast() {
        return false;
    }
    let segments = address.segments();
    // fc00::/7 unique local.
    if (segments[0] & 0xFE00) == 0xFC00 {
        return false;
    }
    // fe80::/10 link-local.
    if (segments[0] & 0xFFC0) == 0xFE80 {
        return false;
    }
    // IPv4-mapped (::ffff:a.b.c.d) and IPv4-compatible (::a.b.c.d).
    if let Some(v4) = address.to_ipv4_mapped() {
        return is_public_v4(v4);
    }
    if segments[..6].iter().all(|segment| *segment == 0) {
        let v4 = Ipv4Addr::new(
            (segments[6] >> 8) as u8,
            (segments[6] & 0xFF) as u8,
            (segments[7] >> 8) as u8,
            (segments[7] & 0xFF) as u8,
        );
        return !v4.is_unspecified() && is_public_v4(v4);
    }
    // 2001:db8::/32 documentation.
    if segments[0] == 0x2001 && segments[1] == 0x0db8 {
        return false;
    }
    // 6to4 (2002::/16), Teredo (2001::/32) and NAT64 (64:ff9b::/96) embed an
    // IPv4 target that the range check above would not see; refuse them whole.
    if segments[0] == 0x2002 || (segments[0] == 0x2001 && segments[1] == 0) {
        return false;
    }
    if segments[0] == 0x0064 && segments[1] == 0xff9b {
        return false;
    }
    true
}

/// A parsed absolute HTTP URL.
struct Target {
    scheme: &'static str,
    host: String,
    port: u16,
    authority: String,
    path: String,
}

impl Target {
    fn parse(url: &str) -> Option<Self> {
        let url = url.trim();
        if url.is_empty() || url.chars().any(|c| c.is_whitespace() || c.is_control()) {
            return None;
        }
        let (scheme, rest) = url.split_once("://")?;
        let (scheme, default_port) = match scheme.to_ascii_lowercase().as_str() {
            "http" => ("http", 80u16),
            "https" => ("https", 443u16),
            _ => return None,
        };
        let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        let authority = &rest[..end];
        if authority.is_empty() || authority.contains('@') || authority.contains('%') {
            return None;
        }
        let (host, port) = if let Some(after_bracket) = authority.strip_prefix('[') {
            let close = after_bracket.find(']')?;
            let host = &after_bracket[..close];
            if host.parse::<Ipv6Addr>().is_err() {
                return None;
            }
            let tail = &after_bracket[close + 1..];
            let port = if tail.is_empty() {
                default_port
            } else {
                tail.strip_prefix(':')?.parse::<u16>().ok()?
            };
            (host.to_string(), port)
        } else if let Some((host, port_text)) = authority.rsplit_once(':') {
            if host.is_empty() || host.contains(':') || port_text.is_empty() {
                return None;
            }
            (host.to_string(), port_text.parse::<u16>().ok()?)
        } else {
            if authority.contains(':') {
                return None;
            }
            (authority.to_string(), default_port)
        };
        if host.is_empty() || port == 0 {
            return None;
        }
        let raw_path = &rest[end..];
        let path = if raw_path.is_empty() {
            "/".to_string()
        } else if raw_path.starts_with('?') {
            format!("/{raw_path}")
        } else {
            let path = raw_path.split('#').next().unwrap_or_default();
            if path.is_empty() {
                "/".to_string()
            } else {
                path.to_string()
            }
        };
        let display_host = if host.contains(':') {
            format!("[{host}]")
        } else {
            host.clone()
        };
        Some(Self {
            scheme,
            host,
            port,
            authority: format!("{display_host}:{port}"),
            path,
        })
    }
}

/// Resolve a redirect `Location` against the current absolute URL.
fn resolve_location(base: &str, location: &str) -> Option<String> {
    let target = Target::parse(base)?;
    let location = location.trim();
    if location.is_empty()
        || location
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
    {
        return None;
    }
    if location.starts_with("http://") || location.starts_with("https://") {
        return Some(location.to_string());
    }
    if let Some(rest) = location.strip_prefix("//") {
        return Some(format!("{}://{rest}", target.scheme));
    }
    let (path, query) = match location.split_once('?') {
        Some((path, query)) => (path, Some(query.split('#').next().unwrap_or_default())),
        None => (location, None),
    };
    let joined = if path.starts_with('/') {
        path.to_string()
    } else {
        let base_path = target.path.split('?').next().unwrap_or("/");
        let directory = match base_path.rfind('/') {
            Some(index) => &base_path[..=index],
            None => "/",
        };
        format!("{directory}{path}")
    };
    let normalized = normalize_path(&joined);
    let mut out = format!("{}://{}{}", target.scheme, target.authority, normalized);
    if let Some(query) = query {
        out.push('?');
        out.push_str(query);
    }
    Some(out)
}

fn normalize_path(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    format!("/{}", parts.join("/"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::ErrorKind;
    use tokio::net::TcpListener;

    fn ip(text: &str) -> IpAddr {
        text.parse().unwrap()
    }

    #[test]
    fn special_addresses_are_blocked() {
        for blocked in [
            "127.0.0.1",
            "127.1.2.3",
            "10.0.0.1",
            "172.16.5.4",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "0.0.0.0",
            "224.0.0.1",
            "255.255.255.255",
            "::1",
            "::",
            "fc00::1",
            "fd12:3456::1",
            "fe80::1",
            "ff02::1",
            "::ffff:127.0.0.1",
            "::ffff:10.0.0.1",
            "::10.0.0.1",
            "2001:db8::1",
        ] {
            assert!(!is_globally_routable(ip(blocked)), "{blocked}");
        }
    }

    #[test]
    fn public_addresses_are_allowed() {
        for public in ["8.8.8.8", "1.1.1.1", "93.184.216.34", "2606:4700::1111"] {
            assert!(is_globally_routable(ip(public)), "{public}");
        }
    }

    #[test]
    fn url_scheme_userinfo_and_port_are_validated() {
        assert!(Target::parse("ftp://example.com/x").is_none());
        assert!(Target::parse("http://user:pass@example.com/x").is_none());
        assert!(Target::parse("http:///x").is_none());
        assert!(Target::parse("http://example.com:0/x").is_none());
        assert!(Target::parse("http://example.com:/x").is_none());
        assert!(Target::parse("http://[fe80::1%25eth0]/x").is_none());
        assert!(Target::parse("not a url").is_none());

        let plain = Target::parse("http://example.com/x?y=1").unwrap();
        assert_eq!(plain.host, "example.com");
        assert_eq!(plain.port, 80);
        assert_eq!(plain.path, "/x?y=1");

        let secure = Target::parse("https://example.com").unwrap();
        assert_eq!(secure.port, 443);
        assert_eq!(secure.path, "/");

        let custom = Target::parse("http://example.com:8080/x").unwrap();
        assert_eq!(custom.port, 8080);

        let ipv6 = Target::parse("http://[::1]:9000/x").unwrap();
        assert_eq!(ipv6.host, "::1");
        assert_eq!(ipv6.port, 9000);
    }

    #[test]
    fn redirects_resolve_against_the_current_url() {
        assert_eq!(
            resolve_location("http://example.com/a/b", "/c").unwrap(),
            "http://example.com:80/c"
        );
        assert_eq!(
            resolve_location("http://example.com/a/b", "c").unwrap(),
            "http://example.com:80/a/c"
        );
        assert_eq!(
            resolve_location("http://example.com/a/b?x=1", "../c").unwrap(),
            "http://example.com:80/c"
        );
        assert_eq!(
            resolve_location("http://example.com/a", "//cdn.example.org/x").unwrap(),
            "http://cdn.example.org/x"
        );
        assert_eq!(
            resolve_location("http://example.com/a", "https://other.example/x").unwrap(),
            "https://other.example/x"
        );
        assert!(resolve_location("http://example.com/a", "").is_none());
    }

    #[test]
    fn image_formats_are_sniffed_from_bytes() {
        assert_eq!(sniff(b"\x89PNG\r\n\x1a\nrest"), Some("image/png"));
        assert_eq!(sniff(&[0xFF, 0xD8, 0xFF, 0xE0]), Some("image/jpeg"));
        assert_eq!(sniff(b"GIF89a....."), Some("image/gif"));
        assert_eq!(sniff(b"RIFF\x00\x00\x00\x00WEBPVP8 "), Some("image/webp"));
        assert_eq!(
            sniff(b"BM\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"),
            Some("image/bmp")
        );
        assert_eq!(sniff(b"II*\0rest"), Some("image/tiff"));
        assert_eq!(sniff(b"MM\0*rest"), Some("image/tiff"));
        assert_eq!(sniff(b"<svg/>"), None);
        assert_eq!(sniff(b"not an image"), None);
    }

    #[test]
    fn the_body_cap_is_enforced_before_buffering() {
        let mut body = vec![0u8; MAX_ASSET_BYTES];
        assert_eq!(append_body(&mut body, b"x"), Err(FetchError::TooLarge));
        assert_eq!(body.len(), MAX_ASSET_BYTES);

        let mut small = Vec::new();
        append_body(&mut small, b"abc").unwrap();
        assert_eq!(small, b"abc");
    }

    /// Minimal HTTP/1.1 server for one GET, without pulling in `tokio::io`'s
    /// utility traits (the crate does not enable that feature).
    async fn serve_once(body: Vec<u8>) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buffer = [0u8; 1024];
            loop {
                match socket.try_read(&mut buffer) {
                    Ok(0) => break,
                    Ok(read) => {
                        request.extend_from_slice(&buffer[..read]);
                        if request.windows(4).any(|window| window == b"\r\n\r\n") {
                            break;
                        }
                    }
                    Err(error) if error.kind() == ErrorKind::WouldBlock => {
                        if socket.readable().await.is_err() {
                            return;
                        }
                    }
                    Err(_) => return,
                }
            }
            let mut response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\n\
                 Connection: close\r\n\r\n",
                body.len()
            )
            .into_bytes();
            response.extend_from_slice(&body);
            let mut written = 0;
            while written < response.len() {
                match socket.try_write(&response[written..]) {
                    Ok(count) => written += count,
                    Err(error) if error.kind() == ErrorKind::WouldBlock => {
                        if socket.writable().await.is_err() {
                            return;
                        }
                    }
                    Err(_) => return,
                }
            }
        });
        address
    }

    fn external_config(allow_loopback: bool) -> ParserConfig {
        ParserConfig {
            external_images: true,
            allow_loopback,
            ..ParserConfig::default()
        }
    }

    #[tokio::test]
    async fn parse_upload_fetches_an_allowed_external_image() {
        let png = b"\x89PNG\r\n\x1a\nfake-external-png".to_vec();
        let address = serve_once(png.clone()).await;
        let source = format!("До ![Печать](http://{address}/img.png) после");
        let parsed = super::super::parse_upload("a.md", source.as_bytes(), &external_config(true))
            .await
            .unwrap();
        let id = md5_hex(&png);
        assert!(
            parsed
                .text
                .contains(&format!("![Печать](rustrag-asset:{id})")),
            "{}",
            parsed.text
        );
        assert_eq!(parsed.assets.len(), 1);
        assert_eq!(parsed.assets[0].mime, "image/png");
        assert!(parsed.skipped.is_empty(), "{:?}", parsed.skipped);
    }

    #[tokio::test]
    async fn parse_upload_blocks_loopback_by_default() {
        let png = b"\x89PNG\r\n\x1a\nfake-external-png".to_vec();
        let address = serve_once(png).await;
        let source = format!("До ![Печать](http://{address}/img.png) после");
        let parsed = super::super::parse_upload("a.md", source.as_bytes(), &external_config(false))
            .await
            .unwrap();
        assert!(parsed.text.contains("[image]"), "{}", parsed.text);
        assert!(parsed.assets.is_empty());
        assert_eq!(parsed.skipped.len(), 1, "{:?}", parsed.skipped);
        assert_eq!(parsed.skipped[0].reason, "blocked address");
    }

    #[tokio::test]
    async fn disabled_external_images_never_touch_the_network() {
        let source = "![Печать](http://127.0.0.1:1/img.png)";
        let parsed =
            super::super::parse_upload("a.md", source.as_bytes(), &ParserConfig::default())
                .await
                .unwrap();
        assert!(parsed.text.contains("[image]"), "{}", parsed.text);
        assert!(parsed.assets.is_empty());
        assert!(parsed.skipped.is_empty());
    }
}
