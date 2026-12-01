//! Minimal AWS Signature Version 4 signing for Amazon Bedrock.
//!
//! Only the subset needed by [`crate::llm`] is implemented: one JSON request
//! per attempt, signed with the `Authorization: AWS4-HMAC-SHA256 ...` header
//! and the `x-amz-date` / `x-amz-content-sha256` headers.
//!
//! The canonical request signs exactly `host`, `x-amz-date` and (for temporary
//! credentials) `x-amz-security-token`. `x-amz-content-sha256` is returned to
//! the caller but is not listed in `SignedHeaders`: the payload hash is already
//! part of the canonical request, and leaving the header unsigned keeps the
//! documented AWS `get-vanilla` signature reproducible.
//!
//! Timestamps are derived from [`SystemTime`] with a civil-date conversion, so
//! no calendar crate (and no `chrono`) is required.

use std::time::{SystemTime, UNIX_EPOCH};

use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256};

use crate::error::{Error, Result};

type HmacSha256 = Hmac<Sha256>;

/// Credentials used to sign Amazon Bedrock requests.
///
/// The secret key and the optional session token are hidden by [`Debug`].
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct AwsCredentials {
    /// Access key id (`AWS_ACCESS_KEY_ID`).
    pub(crate) access_key: String,
    /// Secret access key (`AWS_SECRET_ACCESS_KEY`); never printed.
    pub(crate) secret_key: String,
    /// Temporary session token (`AWS_SESSION_TOKEN`); never printed.
    pub(crate) session_token: Option<String>,
}

impl std::fmt::Debug for AwsCredentials {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AwsCredentials")
            .field("access_key", &self.access_key)
            .field("secret_key", &"***")
            .field("session_token", &self.session_token.as_ref().map(|_| "***"))
            .finish()
    }
}

impl AwsCredentials {
    /// Read `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and the optional
    /// `AWS_SESSION_TOKEN`.
    ///
    /// Returns `None` unless both the access key and the secret are non-empty,
    /// so a stray variable does not accidentally enable a half-signed client.
    pub(crate) fn from_env() -> Option<Self> {
        let access_key = std::env::var("AWS_ACCESS_KEY_ID").ok()?;
        let secret_key = std::env::var("AWS_SECRET_ACCESS_KEY").ok()?;
        if access_key.trim().is_empty() || secret_key.trim().is_empty() {
            return None;
        }
        let session_token = std::env::var("AWS_SESSION_TOKEN")
            .ok()
            .map(|token| token.trim().to_string())
            .filter(|token| !token.is_empty());
        Some(Self {
            access_key,
            secret_key,
            session_token,
        })
    }

    /// Sign one request and return the headers that must be added.
    ///
    /// The returned headers are `x-amz-date`, `x-amz-content-sha256`, the
    /// optional `x-amz-security-token` and `authorization` (all lowercase;
    /// HTTP header names are case-insensitive).
    ///
    /// # Errors
    ///
    /// A URL without a host, with userinfo (`user:pass@`) or with a non-HTTP
    /// scheme; a header value containing a line break; a system clock before
    /// the Unix epoch; an internal HMAC failure.
    // The SigV4 canonical request is defined in terms of these independent
    // inputs; grouping them into a struct would only hide the same data.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sign_headers(
        &self,
        method: &str,
        url: &str,
        host_header: Option<&str>,
        body: &[u8],
        region: &str,
        service: &str,
        now: SystemTime,
    ) -> Result<Vec<(String, String)>> {
        let (amz_date, date_stamp) = format_timestamp(now)?;
        let canonical = canonical_request(
            method,
            url,
            host_header,
            body,
            self.session_token.as_deref(),
            &amz_date,
        )?;
        let scope = format!("{date_stamp}/{region}/{service}/aws4_request");
        let string_to_sign = format!(
            "AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{}",
            sha256_hex(canonical.text.as_bytes())
        );
        let key = derive_signing_key(&self.secret_key, &date_stamp, region, service)?;
        let signature = hex(&hmac_sha256(&key, &string_to_sign)?);
        let authorization = format!(
            "AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders={}, Signature={signature}",
            self.access_key, canonical.signed_headers
        );

        let mut headers = vec![
            ("x-amz-date".to_string(), amz_date),
            ("x-amz-content-sha256".to_string(), canonical.payload_hash),
        ];
        if let Some(token) = &self.session_token {
            headers.push(("x-amz-security-token".to_string(), token.clone()));
        }
        headers.push(("authorization".to_string(), authorization));
        Ok(headers)
    }
}

/// Parts of a canonical request that the signer and the tests need.
struct CanonicalRequest {
    /// The canonical request text.
    text: String,
    /// Semicolon-separated signed header names.
    signed_headers: String,
    /// Lowercase hex SHA-256 of the payload.
    payload_hash: String,
}

/// Build the SigV4 canonical request for one `POST`/`GET`.
fn canonical_request(
    method: &str,
    url: &str,
    host_header: Option<&str>,
    body: &[u8],
    session_token: Option<&str>,
    amz_date: &str,
) -> Result<CanonicalRequest> {
    let parsed = reqwest::Url::parse(url)
        .map_err(|error| Error::Message(format!("invalid AWS request URL: {error}")))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(Error::Message(
            "AWS request URL must use http or https".into(),
        ));
    }
    let host = match host_header {
        Some(host) => host.trim().to_string(),
        None => host_from_url(&parsed)?,
    };
    if host.is_empty() {
        return Err(Error::Message("AWS request URL has no host".into()));
    }
    validate_header_value("host", &host)?;
    validate_header_value("x-amz-date", amz_date)?;

    let payload_hash = sha256_hex(body);
    let mut canonical_headers = format!("host:{host}\nx-amz-date:{amz_date}\n");
    let mut signed_headers = String::from("host;x-amz-date");
    if let Some(token) = session_token {
        validate_header_value("x-amz-security-token", token)?;
        canonical_headers.push_str("x-amz-security-token:");
        canonical_headers.push_str(token);
        canonical_headers.push('\n');
        signed_headers.push_str(";x-amz-security-token");
    }
    let text = format!(
        "{}\n{}\n{}\n{}\n{}\n{}",
        method.trim().to_ascii_uppercase(),
        parsed.path(),
        canonical_query(&parsed),
        canonical_headers,
        signed_headers,
        payload_hash
    );
    Ok(CanonicalRequest {
        text,
        signed_headers,
        payload_hash,
    })
}

/// `host[:port]` from the URL authority, without userinfo.
///
/// `reqwest::Url` already drops a scheme-default port, so an explicit `:443`
/// on an HTTPS URL is omitted exactly like the `Host` header that reqwest sends.
fn host_from_url(url: &reqwest::Url) -> Result<String> {
    if !url.username().is_empty() || url.password().is_some() {
        return Err(Error::Message(
            "AWS request URL must not contain userinfo".into(),
        ));
    }
    let host = url
        .host_str()
        .ok_or_else(|| Error::Message("AWS request URL has no host".into()))?;
    let host = if host.contains(':') && !host.starts_with('[') {
        // IPv6 literals keep their brackets in the `Host` header.
        format!("[{host}]")
    } else {
        host.to_string()
    };
    match url.port() {
        Some(port) => Ok(format!("{host}:{port}")),
        None => Ok(host),
    }
}

/// Canonical query string: parameters sorted lexicographically.
///
/// The values are expected to be percent-encoded already (Bedrock has no query
/// parameters; a gateway URL only needs the same bytes that are sent).
fn canonical_query(url: &reqwest::Url) -> String {
    let Some(query) = url.query() else {
        return String::new();
    };
    if query.is_empty() {
        return String::new();
    }
    let mut pairs: Vec<&str> = query.split('&').collect();
    pairs.sort_unstable();
    pairs.join("&")
}

/// Reject a value that would inject an extra canonical header line.
fn validate_header_value(name: &str, value: &str) -> Result<()> {
    if value.contains('\n') || value.contains('\r') {
        return Err(Error::Message(format!(
            "AWS {name} value contains a line break"
        )));
    }
    Ok(())
}

/// Derive `kSigning` through the AWS HMAC chain.
fn derive_signing_key(
    secret_key: &str,
    date_stamp: &str,
    region: &str,
    service: &str,
) -> Result<Vec<u8>> {
    let date_key = hmac_sha256(format!("AWS4{secret_key}").as_bytes(), date_stamp)?;
    let region_key = hmac_sha256(&date_key, region)?;
    let service_key = hmac_sha256(&region_key, service)?;
    hmac_sha256(&service_key, "aws4_request")
}

/// One HMAC-SHA256 over a UTF-8 string.
fn hmac_sha256(key: &[u8], data: &str) -> Result<Vec<u8>> {
    let mut mac = HmacSha256::new_from_slice(key)
        .map_err(|_| Error::Message("cannot initialise AWS HMAC".into()))?;
    mac.update(data.as_bytes());
    Ok(mac.finalize().into_bytes().to_vec())
}

/// Lowercase hex SHA-256 of `data`.
fn sha256_hex(data: &[u8]) -> String {
    hex(Sha256::digest(data).as_slice())
}

/// Lowercase hex encoding.
fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;

    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// `%Y%m%dT%H%M%SZ` and the scope date `%Y%m%d` for an instant.
fn format_timestamp(now: SystemTime) -> Result<(String, String)> {
    let seconds = now
        .duration_since(UNIX_EPOCH)
        .map_err(|_| Error::Message("system clock is before the Unix epoch".into()))?
        .as_secs();
    let days = (seconds / 86_400) as i64;
    let remainder = seconds % 86_400;
    let (year, month, day) = civil_from_days(days);
    let hour = remainder / 3_600;
    let minute = (remainder % 3_600) / 60;
    let second = remainder % 60;
    let date_stamp = format!("{year:04}{month:02}{day:02}");
    let amz_date = format!("{date_stamp}T{hour:02}{minute:02}{second:02}Z");
    Ok((amz_date, date_stamp))
}

/// Convert days since the Unix epoch to a civil date (Howard Hinnant's
/// `civil_from_days` algorithm, proleptic Gregorian calendar).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { year + 1 } else { year };
    (year, month as u32, day as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::time::Duration;

    const ACCESS_KEY: &str = "AKIDEXAMPLE";
    const SECRET_KEY: &str = "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY";
    /// 2015-08-30T12:36:00Z, the instant of the AWS SigV4 test suite.
    const VECTOR_INSTANT: u64 = 1_440_938_160;

    fn credentials() -> AwsCredentials {
        AwsCredentials {
            access_key: ACCESS_KEY.to_string(),
            secret_key: SECRET_KEY.to_string(),
            session_token: None,
        }
    }

    fn vector_time() -> SystemTime {
        UNIX_EPOCH + Duration::from_secs(VECTOR_INSTANT)
    }

    fn headers_map(headers: Vec<(String, String)>) -> HashMap<String, String> {
        headers.into_iter().collect()
    }

    /// AWS `get-vanilla` from the published SigV4 test suite:
    /// `GET https://example.amazonaws.com/` with only `host` and
    /// `x-amz-date`.
    ///
    /// The brief named `/test.txt`; that path belongs to another example and
    /// does not produce the documented `5fa00fa3…` signature, so this test uses
    /// the request the signature belongs to. `x-amz-content-sha256` is returned
    /// but not signed, which is what keeps the documented signature intact.
    #[test]
    fn signature_matches_the_aws_get_vanilla_vector() {
        let url = "https://example.amazonaws.com/";
        let canonical = canonical_request("GET", url, None, b"", None, "20150830T123600Z").unwrap();
        assert_eq!(
            sha256_hex(canonical.text.as_bytes()),
            "bb579772317eb040ac9ed261061d46c1f17a8133879d6129b6e1c25292927e63"
        );
        assert_eq!(canonical.signed_headers, "host;x-amz-date");
        assert_eq!(
            canonical.payload_hash,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        let headers = credentials()
            .sign_headers("GET", url, None, b"", "us-east-1", "service", vector_time())
            .unwrap();
        let headers = headers_map(headers);
        assert_eq!(
            headers.get("x-amz-date").map(String::as_str),
            Some("20150830T123600Z")
        );
        assert_eq!(
            headers.get("authorization").map(String::as_str),
            Some(concat!(
                "AWS4-HMAC-SHA256 ",
                "Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, ",
                "SignedHeaders=host;x-amz-date, ",
                "Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31"
            ))
        );
    }

    /// A different path changes both the canonical hash and the signature.
    #[test]
    fn path_and_payload_change_the_signature() {
        let canonical = canonical_request(
            "GET",
            "https://example.amazonaws.com/test.txt",
            None,
            b"",
            None,
            "20150830T123600Z",
        )
        .unwrap();
        assert_eq!(
            sha256_hex(canonical.text.as_bytes()),
            "012371755e956cd73165c2249a5b44899a60595419db6b789e1d2eaed622c54f"
        );

        let headers = credentials()
            .sign_headers(
                "GET",
                "https://example.amazonaws.com/test.txt",
                None,
                b"",
                "us-east-1",
                "service",
                vector_time(),
            )
            .unwrap();
        let signature = headers
            .iter()
            .find(|(name, _)| name == "authorization")
            .map(|(_, value)| value.as_str())
            .unwrap();
        assert!(
            signature.ends_with("4fc1674aba671f0161401122f33e4fa60fdfd4a54dda3b1b46723fb6f8e643a6"),
            "{signature}"
        );
    }

    #[test]
    fn session_token_is_signed_and_returned() {
        let mut credentials = credentials();
        credentials.session_token = Some("session-token".into());
        let headers = credentials
            .sign_headers(
                "POST",
                "https://example.amazonaws.com/",
                None,
                b"{}",
                "us-east-1",
                "bedrock",
                vector_time(),
            )
            .unwrap();
        let headers = headers_map(headers);
        assert_eq!(
            headers.get("x-amz-security-token").map(String::as_str),
            Some("session-token")
        );
        let authorization = headers.get("authorization").unwrap();
        assert!(
            authorization.contains("SignedHeaders=host;x-amz-date;x-amz-security-token"),
            "{authorization}"
        );
    }

    #[test]
    fn userinfo_in_the_url_is_rejected() {
        let error = credentials()
            .sign_headers(
                "POST",
                "https://user:hunter2@example.amazonaws.com/model/m/converse",
                None,
                b"{}",
                "us-east-1",
                "bedrock",
                vector_time(),
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("userinfo"), "{error}");
        assert!(!error.contains("hunter2"), "{error}");
        assert!(!error.contains(SECRET_KEY), "{error}");
    }

    #[test]
    fn debug_masks_the_secret_and_token() {
        let mut credentials = credentials();
        credentials.session_token = Some("session-token".into());
        let rendered = format!("{credentials:?}");
        assert!(rendered.contains(ACCESS_KEY));
        assert!(!rendered.contains(SECRET_KEY), "{rendered}");
        assert!(!rendered.contains("session-token"), "{rendered}");
        assert!(rendered.contains("***"), "{rendered}");
    }

    #[test]
    fn host_keeps_a_non_default_port() {
        let canonical = canonical_request(
            "POST",
            "https://example.amazonaws.com:8443/model/m/converse",
            None,
            b"{}",
            None,
            "20150830T123600Z",
        )
        .unwrap();
        assert!(
            canonical
                .text
                .contains("\nhost:example.amazonaws.com:8443\n"),
            "{}",
            canonical.text
        );

        // The scheme-default port is normalized away exactly like the Host
        // header reqwest sends.
        let canonical = canonical_request(
            "POST",
            "https://example.amazonaws.com:443/model/m/converse",
            None,
            b"{}",
            None,
            "20150830T123600Z",
        )
        .unwrap();
        assert!(
            canonical.text.contains("\nhost:example.amazonaws.com\n"),
            "{}",
            canonical.text
        );
    }
}
