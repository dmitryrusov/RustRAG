//! Refuse writes on a query-only server.
//!
//! With `--vector-ann` the server keeps the vectors in Qdrant and cannot save a
//! workspace. A handler that changed the in-memory state first and failed on
//! `save` would answer 500 and leave a state that is not on disk, so every route
//! that changes documents or records is refused before the handler runs.

use axum::extract::{Request, State};
use axum::http::Method;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use super::{ApiError, AppState};

const MESSAGE: &str =
    "this server is query-only (--vector-ann); index and edit with rustrag-reindex";

/// True for a request that changes documents, records or the graph.
fn changes_data(method: &Method, path: &str) -> bool {
    if !matches!(
        *method,
        Method::POST | Method::PUT | Method::PATCH | Method::DELETE
    ) {
        return false;
    }
    let segments: Vec<&str> = path.trim_matches('/').split('/').collect();
    match segments.as_slice() {
        ["documents", "paginated" | "cancel_pipeline"] => false,
        ["documents", ..] | ["graph", ..] => true,
        ["workspaces", _] => true,
        ["workspaces", _, "index" | "chunks" | "save" | "records"] => true,
        _ => false,
    }
}

pub(super) async fn refuse_writes(
    State(state): State<AppState>,
    request: Request,
    next: Next,
) -> Response {
    if state.registry.query_only() && changes_data(request.method(), request.uri().path()) {
        return ApiError::conflict(MESSAGE).into_response();
    }
    next.run(request).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_are_told_from_reads() {
        let post = Method::POST;
        for path in [
            "/documents/text",
            "/documents/texts",
            "/documents/upload",
            "/documents/scan",
            "/documents/reprocess_failed",
            "/documents/recovery/force_reset",
            "/documents/source_conflicts/repair",
            "/graph/entity/edit",
            "/graph/entities/merge",
            "/workspaces/gost",
            "/workspaces/gost/index",
            "/workspaces/gost/chunks",
            "/workspaces/gost/save",
            "/workspaces/gost/records",
        ] {
            assert!(changes_data(&post, path), "{path}");
        }
        assert!(changes_data(&Method::DELETE, "/documents"));
        assert!(changes_data(&Method::DELETE, "/documents/delete_document"));
        assert!(changes_data(&Method::DELETE, "/graph/entity/delete"));
        for path in [
            "/documents/paginated",
            "/documents/cancel_pipeline",
            "/query",
            "/query/data",
            "/workspaces/gost/query",
            "/workspaces/gost/close",
            "/login",
            "/api/chat",
        ] {
            assert!(!changes_data(&post, path), "{path}");
        }
        assert!(!changes_data(&Method::GET, "/documents/scan/status/x"));
        assert!(!changes_data(&Method::GET, "/graph/label/list"));
        assert!(!changes_data(&Method::GET, "/workspaces/gost"));
    }
}
