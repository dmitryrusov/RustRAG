//! Workspace storage: chunks, graph records, vectors and BM25.
//!
//! Two backends share one in-memory model:
//!
//! - the file backend is a directory of line-delimited JSON records plus one
//!   binary vector file, committed as a generation and published by an atomic
//!   `meta.json` replace;
//! - the PostgreSQL backend stores the same records in `rustrag_*` tables and
//!   reconciles them in one transaction on save.
//!
//! Both keep insertion order and validity windows identical, so retrieval and
//! the API do not know which one is in use. Embeddings can live in Qdrant and the
//! graph in Neo4j; both reconcile incrementally by content hash/key and keep the
//! same windows, order and delete contracts.
//! [`Workspace::delete_with_stores`] removes the metadata-named stores before
//! the records, without loading the workspace.

mod blobs;
pub mod delete;
pub mod file;
mod graph;
mod graph_keys;
mod graph_names;
pub mod ingest;
pub mod maintenance;
mod neo4j;
mod ordinals;
mod owner;
pub mod persist;
mod postgres;
mod postgres_graph;
mod qdrant;
pub mod records;
pub mod registry;
pub mod snapshot;
mod vector_ledger;
mod vector_windows;
pub mod workspace;

/// Optional external stores for a workspace.
#[derive(Clone, Copy, Default)]
pub struct StoreConfigs<'a> {
    /// Qdrant vector store.
    pub vectors: Option<&'a VectorStoreConfig>,
    /// External graph store (Neo4j or PostgreSQL).
    pub graph: Option<&'a GraphStoreConfig>,
}

pub use delete::DeletionReport;
pub use ingest::{chunk_document, index_document, IndexOptions};
pub use maintenance::{
    EntityCreate, EntityEdit, GraphReport, RelationCreate, RelationEdit, RemovalReport,
};
pub use neo4j::GraphStoreConfig;
pub use qdrant::VectorStoreConfig;
pub use records::{
    AssetRecord, DocStatus, DocStatusRecord, DocumentRecord, LlmCacheEntry, StoredChunk,
    StoredEntity, StoredRelation, VectorKind, VectorRecord, Window,
};
pub use registry::{validate_name, WorkspaceRegistry, WorkspaceSummary};
pub use snapshot::{relation_id, visible_chunk_ids, Snapshot};
pub use workspace::{GraphSlice, StoredHit, Workspace, WorkspaceInfo};
