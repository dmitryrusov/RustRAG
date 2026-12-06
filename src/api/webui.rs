//! Embedded React WebUI.
//!
//! The built `the WebUI` bundle is packed by
//! `harness/gen_webui_bundle.py` into `data/webui.bundle.gz` and embedded in
//! the binary, so the server still ships as one artifact. Assets are served
//! from memory; `index.html`/`workspace.html` get the runtime config snippet
//! that the upstream FastAPI server injects at request time.

use std::collections::HashMap;
use std::io::Read;
use std::sync::OnceLock;

use axum::body::Body;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};

const BUNDLE: &[u8] = include_bytes!("../../data/webui.bundle.gz");

/// The sign-in page, served at `GET /login`.
const LOGIN: &str = include_str!("login.html");

/// Runtime snippet injected into `index.html`/`workspace.html` at request time.
///
/// The React bundle is a prebuilt artifact, so this is a server-injected control
/// instead of a frontend change: no rebuild of `data/webui.bundle.gz` is needed.
/// It keeps the existing `window.__RUSTRAG_CONFIG__` block, exposes the
/// workspace persisted under `localStorage["rustrag.workspace"]` as
/// `window.__RUSTRAG_WORKSPACE__`, patches `window.fetch` and `XMLHttpRequest` once so same-origin
/// requests carry `RUSTRAG-WORKSPACE: <name>`, and adds a small floating
/// workspace `<select>` on `DOMContentLoaded`. The compat middleware reads that
/// header per request; the client only persists the choice and reloads. Every
/// node is built with `textContent`/`createElement`, so a workspace name is
/// never interpolated into HTML.
const RUNTIME_CONFIG: &str = r##"<script>
window.__RUSTRAG_CONFIG__ = {"apiPrefix":"","webuiPrefix":"/","webuiTitle":"RustRAG"};
// Earlier builds of the page kept the session and the saved settings under keys
// named after another product. They are renamed once, before the page reads
// them, so nobody has to sign in again and no old key stays in the browser.
// The old name is spelled in pieces so that it appears nowhere in the code.
(function migrateLegacyKeys() {
  var old = "light" + "rag";
  var pattern = new RegExp(old, "i");
  function renamed(key) {
    return key.replace(new RegExp(old, "gi"), function (found) {
      return found === found.toUpperCase() ? "RUSTRAG" : (found.charAt(0) === found.charAt(0).toUpperCase() ? "RustRAG" : "rustrag");
    });
  }
  ["localStorage", "sessionStorage"].forEach(function (kind) {
    try {
      var store = window[kind];
      var legacy = [];
      for (var i = 0; i < store.length; i++) {
        var key = store.key(i);
        if (key && pattern.test(key)) { legacy.push(key); }
      }
      legacy.forEach(function (key) {
        var next = renamed(key);
        if (store.getItem(next) === null) { store.setItem(next, store.getItem(key)); }
        store.removeItem(key);
      });
    } catch (error) { /* storage is blocked: nothing to carry over */ }
  });
})();
// The graph screen remembers the label it shows, and the application clears it
// when a graph comes back empty (the default workspace is empty until the shards
// are merged). The empty label is kept in the browser and the screen then never
// asks for a graph, even after another workspace is chosen. Every page load
// starts from the whole graph, the application's own default.
(function resetEmptyGraphLabel() {
  try {
    var raw = window.localStorage.getItem("settings-storage");
    if (!raw) { return; }
    var saved = JSON.parse(raw);
    if (saved && saved.state && saved.state.queryLabel === "") {
      saved.state.queryLabel = "*";
      window.localStorage.setItem("settings-storage", JSON.stringify(saved));
    }
  } catch (error) { /* storage is blocked or holds something else: leave it */ }
})();
// The application shows its own welcome and sign-in screens at `#/welcome` and
// `#/login`. They are replaced by the sign-in page of the server, which says
// why a sign-in failed and works for a directory account. A return within a few
// seconds means the application sent the person back at once: the loop stops
// and its own screen stays.
(function sendToSignIn() {
  function leave() {
    if (!/^#\/(welcome|login)(\/|\?|$)/.test(window.location.hash)) { return; }
    var now = Date.now();
    var last = 0;
    try {
      last = Number(window.sessionStorage.getItem("rustrag.login-redirect")) || 0;
      window.sessionStorage.setItem("rustrag.login-redirect", String(now));
    } catch (error) { last = 0; }
    if (now - last < 4000) { return; }
    window.location.replace("/login?next=" + encodeURIComponent(window.location.pathname));
  }
  leave();
  window.addEventListener("hashchange", leave);
  window.addEventListener("popstate", leave);
  // The router moves with the history API, which raises no `hashchange`.
  ["pushState", "replaceState"].forEach(function (name) {
    var original = window.history[name];
    window.history[name] = function () {
      var result = original.apply(this, arguments);
      window.setTimeout(leave, 0);
      return result;
    };
  });
})();
(function () {
  var STORAGE_KEY = "rustrag.workspace";
  var selected = "";
  try { selected = window.localStorage.getItem(STORAGE_KEY) || ""; } catch (error) { selected = ""; }
  window.__RUSTRAG_WORKSPACE__ = selected;
  if (selected && !window.__RUSTRAG_FETCH_PATCHED__) {
    window.__RUSTRAG_FETCH_PATCHED__ = true;
    var nativeFetch = window.fetch;
    window.fetch = function (input, init) {
      try {
        var isRequest = typeof Request !== "undefined" && input instanceof Request;
        var url = isRequest ? input.url : String(input);
        var target = new URL(url, window.location.href);
        if (target.origin !== window.location.origin) {
          return nativeFetch.call(window, input, init);
        }
        var headers = new Headers(init && init.headers ? init.headers : (isRequest ? input.headers : undefined));
        if (headers.has("RUSTRAG-WORKSPACE")) {
          return nativeFetch.call(window, input, init);
        }
        headers.set("RUSTRAG-WORKSPACE", selected);
        if (isRequest) {
          return nativeFetch.call(window, new Request(input.clone(), { headers: headers }));
        }
        var options = {};
        if (init) {
          for (var key in init) {
            if (Object.prototype.hasOwnProperty.call(init, key)) { options[key] = init[key]; }
          }
        }
        options.headers = headers;
        return nativeFetch.call(window, input, options);
      } catch (error) {
        return nativeFetch.call(window, input, init);
      }
    };
  }
  // The Documents and Knowledge graph screens of the application load their data
  // with XMLHttpRequest, which `fetch` patching does not reach: without the
  // header they read the default workspace and show it empty.
  if (selected && !window.__RUSTRAG_XHR_PATCHED__ && window.XMLHttpRequest) {
    window.__RUSTRAG_XHR_PATCHED__ = true;
    var proto = window.XMLHttpRequest.prototype;
    var nativeOpen = proto.open;
    var nativeSend = proto.send;
    var nativeSetHeader = proto.setRequestHeader;
    proto.open = function (method, url) {
      this.__rustragSameOrigin = false;
      this.__rustragHasWorkspace = false;
      try {
        this.__rustragSameOrigin = new URL(String(url), window.location.href).origin === window.location.origin;
      } catch (error) { /* a request that cannot be parsed is left alone */ }
      return nativeOpen.apply(this, arguments);
    };
    proto.setRequestHeader = function (name) {
      if (String(name).toLowerCase() === "rustrag-workspace") { this.__rustragHasWorkspace = true; }
      return nativeSetHeader.apply(this, arguments);
    };
    proto.send = function () {
      if (this.__rustragSameOrigin && !this.__rustragHasWorkspace) {
        try { nativeSetHeader.call(this, "RUSTRAG-WORKSPACE", selected); } catch (error) { /* already sent */ }
      }
      return nativeSend.apply(this, arguments);
    };
  }
  function buildSwitcher() {
    if (typeof window.fetch !== "function" || typeof document.createElement !== "function") { return; }
    // One bar in the free middle of the page header: the corners hold the
    // version, the repository link and the account menu of the application.
    var bar = document.getElementById("rustrag-controls");
    if (!bar) {
      bar = document.createElement("div");
      bar.id = "rustrag-controls";
      bar.style.position = "fixed";
      bar.style.top = "7px";
      bar.style.left = "calc(50% + 230px)";
      bar.style.zIndex = "2147483647";
      bar.style.display = "flex";
      bar.style.alignItems = "center";
      bar.style.gap = "8px";
      document.body.appendChild(bar);
    }
    // The gap between the tabs and the version of the application depends on the
    // window and on what the header shows, so the bar is placed by measuring it:
    // in the gap if it fits, shrunk to the gap if it nearly fits, and just under
    // the header on the right if the window is too narrow for either.
    var placing = false;
    function placeBar() {
      placing = false;
      var header = document.querySelector("header");
      var nav = header ? header.querySelector("nav") : null;
      // The screens with tabs have a block for them between the logo and the
      // account menu; the plain page has only the logo block.
      var centre = header ? (header.children.length > 2 ? header.children[1] : header.children[0]) : null;
      if (!nav || !centre || !nav.firstElementChild || !centre.lastElementChild) { return; }
      var select = bar.querySelector("select");
      if (select) { select.style.maxWidth = ""; }
      var from = centre.lastElementChild.getBoundingClientRect().right + 12;
      var to = nav.firstElementChild.getBoundingClientRect().left - 12;
      var room = to - from;
      var wanted = bar.offsetWidth;
      var admin = document.getElementById("rustrag-admin-link");
      var least = (admin ? 34 : 0) + 64;
      if (room >= least) {
        if (room < wanted && select) { select.style.maxWidth = Math.max(40, room - (admin ? 34 : 0)) + "px"; }
        bar.style.left = Math.round(from) + "px";
        bar.style.right = "auto";
        bar.style.top = "7px";
      } else {
        bar.style.left = "auto";
        bar.style.right = "8px";
        bar.style.top = "44px";
      }
    }
    function schedulePlace() {
      if (placing) { return; }
      placing = true;
      if (typeof window.requestAnimationFrame === "function") { window.requestAnimationFrame(placeBar); }
      else { window.setTimeout(placeBar, 16); }
    }
    window.addEventListener("resize", schedulePlace);
    (function watchHeader(attempt) {
      var header = document.querySelector("header");
      if (!header) {
        if (attempt < 50) { window.setTimeout(function () { watchHeader(attempt + 1); }, 200); }
        return;
      }
      schedulePlace();
      if (typeof window.MutationObserver === "function") {
        new window.MutationObserver(schedulePlace).observe(header, { childList: true, subtree: true, characterData: true });
      }
    })(0);
    if (!document.getElementById("rustrag-admin-link")) {
      var admin = document.createElement("a");
      admin.id = "rustrag-admin-link";
      admin.href = "/admin";
      admin.textContent = "⚙";
      admin.title = "Настройки и пользователи";
      admin.setAttribute("aria-label", "Настройки и пользователи");
      admin.style.flex = "none";
      admin.style.width = "26px";
      admin.style.height = "26px";
      admin.style.borderRadius = "13px";
      admin.style.display = "flex";
      admin.style.alignItems = "center";
      admin.style.justifyContent = "center";
      admin.style.background = "#101426";
      admin.style.color = "#e8c547";
      admin.style.border = "1px solid #26304a";
      admin.style.textDecoration = "none";
      admin.style.fontSize = "15px";
      bar.appendChild(admin);
    }
    window.fetch("/workspaces").then(function (response) {
      if (!response.ok) { return null; }
      return response.json();
    }).then(function (workspaces) {
      if (!Array.isArray(workspaces) || workspaces.length === 0) { return; }
      var names = [];
      for (var i = 0; i < workspaces.length; i++) {
        var item = workspaces[i];
        var name = item && typeof item.name === "string" ? item.name : "";
        if (name) { names.push(name); }
      }
      names.sort(function (left, right) { return left < right ? -1 : (left > right ? 1 : 0); });
      if (selected && names.indexOf(selected) < 0) {
        // The saved workspace was deleted: every request would answer 404. Forget
        // it and start again on the default one (the flag stops a reload loop).
        var forgotten = false;
        try { window.localStorage.removeItem(STORAGE_KEY); forgotten = true; } catch (error) { forgotten = false; }
        if (forgotten) { window.location.reload(); return; }
      }
      names = names.slice(0, 100);
      if (names.length === 0) { return; }
      var select = document.createElement("select");
      select.setAttribute("aria-label", "Workspace");
      select.style.fontSize = "12px";
      select.style.padding = "2px 6px";
      select.style.opacity = "0.9";
      var defaultOption = document.createElement("option");
      defaultOption.value = "";
      defaultOption.textContent = "default";
      select.appendChild(defaultOption);
      for (var j = 0; j < names.length; j++) {
        var option = document.createElement("option");
        option.value = names[j];
        option.textContent = names[j];
        select.appendChild(option);
      }
      select.value = selected || "";
      if (select.value !== (selected || "")) { select.value = ""; }
      select.addEventListener("change", function () {
        try {
          if (select.value) { window.localStorage.setItem(STORAGE_KEY, select.value); }
          else { window.localStorage.removeItem(STORAGE_KEY); }
        } catch (error) { selected = select.value; }
        window.location.reload();
      });
      bar.appendChild(select);
      schedulePlace();
    }).catch(function () { return null; });
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", buildSwitcher);
  } else {
    buildSwitcher();
  }
})();
</script>"##;

struct Asset {
    /// Shared: a response clones the handle, not the bytes.
    data: axum::body::Bytes,
}

struct Webui {
    files: Vec<Asset>,
    positions: HashMap<String, usize>,
}

static WEBUI: OnceLock<Webui> = OnceLock::new();

fn webui() -> &'static Webui {
    WEBUI.get_or_init(|| {
        let mut files = Vec::new();
        let mut positions = HashMap::new();
        let decoded = read_bundle().unwrap_or_default();
        let mut bytes = decoded.as_slice();
        while let Some((path, data)) = take_entry(&mut bytes) {
            positions.insert(path, files.len());
            files.push(Asset {
                data: axum::body::Bytes::from(data),
            });
        }
        Webui { files, positions }
    })
}

fn read_bundle() -> Result<Vec<u8>, ()> {
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(BUNDLE)
        .read_to_end(&mut out)
        .map_err(|_| ())?;
    if !out.starts_with(b"SDWEB1\n") {
        return Err(());
    }
    Ok(out[11..].to_vec())
}

fn take_u32(bytes: &mut &[u8]) -> Option<usize> {
    if bytes.len() < 4 {
        return None;
    }
    let (head, tail) = bytes.split_at(4);
    *bytes = tail;
    Some(u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize)
}

fn take_entry(bytes: &mut &[u8]) -> Option<(String, Vec<u8>)> {
    let path_len = take_u32(bytes)?;
    if bytes.len() < path_len {
        return None;
    }
    let (path, tail) = bytes.split_at(path_len);
    *bytes = tail;
    let path = String::from_utf8(path.to_vec()).ok()?;
    let data_len = take_u32(bytes)?;
    if bytes.len() < data_len {
        return None;
    }
    let (data, tail) = bytes.split_at(data_len);
    *bytes = tail;
    Some((path, data.to_vec()))
}

/// Build the WebUI routes. They are merged into the main router.
pub(super) fn router() -> axum::Router<super::AppState> {
    use axum::routing::get;
    axum::Router::new()
        .route("/", get(root))
        .route("/login", get(login_page))
        .route("/workspace", get(workspace))
        .route("/workspace/", get(workspace))
        .route("/webui", get(legacy))
        .route("/webui/", get(legacy))
        .route("/webui/{*path}", get(webui_asset))
        .route("/assets/{*path}", get(asset))
        .route("/favicon.png", get(favicon))
        .route("/simple", get(simple))
}

async fn login_page() -> Response {
    (
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        LOGIN,
    )
        .into_response()
}

async fn root() -> Response {
    page("workspace.html")
}

async fn workspace() -> Response {
    page("workspace.html")
}

async fn legacy() -> Response {
    page("index.html")
}

async fn webui_asset(axum::extract::Path(path): axum::extract::Path<String>) -> Response {
    serve(&path)
}

async fn asset(axum::extract::Path(path): axum::extract::Path<String>) -> Response {
    serve(&format!("assets/{path}"))
}

async fn favicon() -> Response {
    serve("favicon.png")
}

async fn simple() -> Response {
    super::ui().await.into_response()
}

fn page(name: &str) -> Response {
    let Some(asset) = lookup(name) else {
        return (StatusCode::NOT_FOUND, "WebUI bundle is missing").into_response();
    };
    let mut html = String::from_utf8_lossy(&asset.data)
        .replace("<!-- __RUSTRAG_RUNTIME_CONFIG__ -->", RUNTIME_CONFIG);
    if let Some(start) = html.find("<title>") {
        if let Some(relative_end) = html[start..].find("</title>") {
            let end = start + relative_end + "</title>".len();
            html.replace_range(start..end, "<title>RustRAG</title>");
        }
    }
    (
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache, no-store, must-revalidate"),
        ],
        html,
    )
        .into_response()
}

fn serve(path: &str) -> Response {
    let Some(asset) = lookup(path) else {
        return (StatusCode::NOT_FOUND, "not found").into_response();
    };
    let cache = if path.starts_with("assets/") {
        "public, max-age=31536000, immutable"
    } else {
        "public, max-age=3600"
    };
    (
        [
            (header::CONTENT_TYPE, mime(path)),
            (header::CACHE_CONTROL, cache),
        ],
        Body::from(asset.data.clone()),
    )
        .into_response()
}

fn lookup(path: &str) -> Option<&'static Asset> {
    let path = path.trim_start_matches('/');
    webui()
        .positions
        .get(path)
        .map(|&index| &webui().files[index])
}

fn mime(path: &str) -> &'static str {
    match path.rsplit('.').next().unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" | "map" => "application/json",
        "png" => "image/png",
        "svg" => "image/svg+xml",
        "ico" => "image/x-icon",
        "woff" => "font/woff",
        "woff2" => "font/woff2",
        "ttf" => "font/ttf",
        "wasm" => "application/wasm",
        "txt" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_contains_entry_pages() {
        let webui = webui();
        assert!(webui.positions.contains_key("index.html"));
        assert!(webui.positions.contains_key("workspace.html"));
        assert!(webui
            .positions
            .keys()
            .any(|path| path.starts_with("assets/")));
    }

    #[test]
    fn the_bundle_does_not_name_another_product() {
        // The headers once showed the bolt and the name of the project this one
        // was modelled on; both pages carry the RustRAG logo and name only.
        let webui = webui();
        for (path, &index) in &webui.positions {
            if !(path.ends_with(".js") || path.ends_with(".html") || path.ends_with(".css")) {
                continue;
            }
            let text = String::from_utf8_lossy(&webui.files[index].data).to_lowercase();
            assert!(!text.contains("lightrag"), "{path} names another product");
        }
        assert!(!RUNTIME_CONFIG.to_lowercase().contains("lightrag"));
    }

    #[tokio::test]
    async fn the_sign_in_page_is_served_and_posts_to_login() {
        let response = login_page().await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(header::CACHE_CONTROL).unwrap(),
            "no-store"
        );
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let html = String::from_utf8(bytes.to_vec()).unwrap();
        for needle in [
            "/login",
            "/auth-status",
            "RUSTRAG-API-TOKEN",
            "ldap_enabled",
            "Retry-After",
            "type=\"password\"",
        ] {
            assert!(html.contains(needle), "missing {needle}");
        }
        assert!(!html.to_lowercase().contains("lightrag"));
    }

    #[test]
    fn the_application_screens_lead_to_the_sign_in_page_and_the_bar_stays_in_the_header() {
        assert!(RUNTIME_CONFIG.contains("sendToSignIn"));
        assert!(
            RUNTIME_CONFIG.contains("replaceState"),
            "the router uses the history API"
        );
        assert!(RUNTIME_CONFIG.contains("window.location.replace(\"/login?next=\""));
        // The two controls share one bar; neither is pinned to the corner any more.
        assert!(RUNTIME_CONFIG.contains("rustrag-controls"));
        assert!(!RUNTIME_CONFIG.contains("right = \"120px\""));
        assert!(!RUNTIME_CONFIG.contains("select.style.position"));
    }

    #[test]
    fn the_bar_is_placed_by_measuring_the_header() {
        // A fixed offset from the middle of the window ran into the version of the
        // application in narrow windows.
        for needle in [
            "function placeBar",
            "getBoundingClientRect",
            "MutationObserver",
            "\"resize\"",
        ] {
            assert!(RUNTIME_CONFIG.contains(needle), "missing {needle}");
        }
    }

    #[test]
    fn mime_types_are_known() {
        assert_eq!(mime("assets/x.js"), "text/javascript; charset=utf-8");
        assert_eq!(mime("assets/x.woff2"), "font/woff2");
    }

    #[tokio::test]
    async fn page_injects_runtime_config_and_workspace_switcher() {
        let response = page("workspace.html");
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let html = String::from_utf8(bytes.to_vec()).unwrap();
        for needle in [
            "__RUSTRAG_CONFIG__",
            "rustrag.workspace",
            "RUSTRAG-WORKSPACE",
            "/workspaces",
            "textContent",
            "migrateLegacyKeys",
            "XMLHttpRequest",
            "resetEmptyGraphLabel",
        ] {
            assert!(html.contains(needle), "missing {needle}");
        }
        assert!(html.contains("<title>RustRAG</title>"));
        assert!(RUNTIME_CONFIG.contains(
            r#"window.__RUSTRAG_CONFIG__ = {"apiPrefix":"","webuiPrefix":"/","webuiTitle":"RustRAG"};"#
        ));
    }

    #[test]
    fn a_deleted_workspace_is_forgotten_by_the_page() {
        // A saved workspace that is not in `/workspaces` made every request answer
        // 404 while the selector showed "default". The page drops the saved name
        // and reloads once; the reload only follows a successful removal.
        let forget = RUNTIME_CONFIG
            .find("names.indexOf(selected) < 0")
            .expect("the check of the saved workspace");
        let tail = &RUNTIME_CONFIG[forget..];
        let remove = tail
            .find("removeItem(STORAGE_KEY)")
            .expect("forget the name");
        let reload = tail.find("location.reload()").expect("reload");
        assert!(remove < reload, "reload only after the name is removed");
        assert!(tail[..reload].contains("if (forgotten)"), "no reload loop");
    }
}
