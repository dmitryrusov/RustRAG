//! On-disk records of a workspace.
//!
//! The format is line-delimited JSON for human inspection and diffing. Vectors
//! live in a separate binary file (`vectors.bin`) because a JSON array of floats
//! is large and slow to parse.

use serde::{Deserialize, Serialize};

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;

use crate::edition::{Date, DocumentMeta};
use crate::error::{Error, Result};
use crate::ids::md5_hex;
use crate::retrieval::graph::{Chunk, Entity, Relation};

/// Validity window inherited from the source document.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Window {
    /// First valid day (inclusive).
    pub valid_from: Option<Date>,
    /// First invalid day (exclusive).
    pub valid_to: Option<Date>,
}

impl Window {
    /// Window of a document.
    pub fn from_meta(meta: &DocumentMeta) -> Self {
        Self {
            valid_from: meta.effective_from(),
            valid_to: meta.valid_to,
        }
    }

    /// True when `date` falls inside the window.
    pub fn is_valid_on(&self, date: Date) -> bool {
        date == Date::ALL
            || (self.valid_from.is_none_or(|from| from <= date)
                && self.valid_to.is_none_or(|to| date < to))
    }

    /// Extend this window with another one.
    ///
    /// Used when identical content appears in several editions: the content is
    /// stored once, but must be visible for the union of their windows.
    pub fn merge(&mut self, other: &Window) {
        self.valid_from = match (self.valid_from, other.valid_from) {
            (Some(left), Some(right)) => Some(left.min(right)),
            _ => None,
        };
        self.valid_to = match (self.valid_to, other.valid_to) {
            (Some(left), Some(right)) => Some(left.max(right)),
            _ => None,
        };
    }
}

/// A document registered in the workspace.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DocumentRecord {
    /// Stable document id.
    pub id: String,
    /// Source path or title.
    pub source: String,
    /// Content hash.
    pub content_hash: String,
    /// Work identifier across editions.
    #[serde(default)]
    pub work: Option<String>,
    /// Default legal code alias.
    #[serde(default)]
    pub code: Option<String>,
    /// Validity window.
    #[serde(default)]
    pub window: Window,
    /// Explicitly declared end date before edition chaining closed the window.
    ///
    /// `window.valid_to` can be derived from the next edition; this field keeps
    /// the original endpoint so deleting that next edition can reopen this one.
    #[serde(default)]
    pub declared_to: Option<Date>,
}

/// Lifecycle of one ingested document.
///
/// The vocabulary matches the source's `DocStatus`: a queued document is
/// `pending`, the pipeline marks it `processing`, an optional provider pass is
/// `analyzing`, and the terminal states are `processed` and `failed`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DocStatus {
    /// Accepted into the queue, not started yet.
    #[default]
    Pending,
    /// A DOCX/PDF/scan is being converted to text.
    Parsing,
    /// Chunking and rule extraction are running.
    Processing,
    /// A provider call (extraction) is running.
    Analyzing,
    /// Indexed; the document and its records are stored.
    Processed,
    /// Stopped by an error; the message is kept for `/documents/track_status`.
    Failed,
}

impl DocStatus {
    /// Lowercase name used by the API and the persisted record.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Parsing => "parsing",
            Self::Processing => "processing",
            Self::Analyzing => "analyzing",
            Self::Processed => "processed",
            Self::Failed => "failed",
        }
    }

    /// True when no further transition will happen without a retry.
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Processed | Self::Failed)
    }
}

/// Processing status of one document.
///
/// The status is stored next to the records (not derived from them), so a queued
/// or failed document is visible in the WebUI before it has chunks. A processed
/// document written by an older version without a status row is reported as
/// `processed` by the API fallback.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DocStatusRecord {
    /// Stable document id (the content id used by the document record).
    pub id: String,
    /// Id shared by every document of one upload/batch request.
    #[serde(default)]
    pub track_id: String,
    /// Current lifecycle state.
    #[serde(default)]
    pub status: DocStatus,
    /// First characters of the text, for the WebUI preview.
    #[serde(default)]
    pub content_summary: String,
    /// Character length of the text.
    #[serde(default)]
    pub content_length: usize,
    /// Chunks written for this document.
    #[serde(default)]
    pub chunks_count: usize,
    /// Creation timestamp (RFC 3339, UTC).
    #[serde(default)]
    pub created_at: String,
    /// Last transition timestamp (RFC 3339, UTC).
    #[serde(default)]
    pub updated_at: String,
    /// Source path or title.
    #[serde(default)]
    pub file_path: String,
    /// Free-form metadata (work, code, validity window, duplicate notes).
    #[serde(default)]
    pub metadata: serde_json::Value,
    /// Failure reason, when `status` is `failed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_msg: Option<String>,
}

/// One cached LLM response.
///
/// The key hashes the model, the system prompt, the question and the context,
/// so a cache hit cannot answer a different question or reuse a different
/// model's wording. `created_at` is Unix seconds and only drives pruning.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmCacheEntry {
    /// Cache key (`args_hash` of model/system/question/context).
    pub key: String,
    /// Cached answer text.
    pub response: String,
    /// Unix timestamp of the last write.
    #[serde(default)]
    pub created_at: i64,
}

/// A stored chunk with pre-computed BM25 terms.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StoredChunk {
    /// Chunk id (`chunk-…`).
    pub id: String,
    /// Owning document id.
    pub document_id: String,
    /// Chunk text.
    pub content: String,
    /// Source path.
    pub file_path: String,
    /// Validity window inherited from the document.
    #[serde(default)]
    pub window: Window,
    /// True when identical text is shared by several documents/editions.
    #[serde(default)]
    pub shared: bool,
    /// Every document that contains this identical chunk.
    ///
    /// Older workspaces only have `document_id`; an empty list means "just the
    /// owning document". Deletion uses this list to keep a shared chunk alive
    /// while at least one document still references it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub document_ids: Vec<String>,
    /// BM25 body terms (lemmas, negation markers, optional bigrams).
    #[serde(default)]
    pub terms: Vec<String>,
    /// BM25 keyword terms (legal identifiers, surnames).
    #[serde(default)]
    pub keywords: Vec<String>,
    /// Parent heading breadcrumb (`h1 → h2`) inherited from the source text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_headings: Option<String>,
}

/// A stored entity.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StoredEntity {
    /// Entity name.
    pub name: String,
    /// Owning document id, when the record came from a document.
    #[serde(default)]
    pub document_id: Option<String>,
    /// Entity type.
    #[serde(default)]
    pub entity_type: String,
    /// Description.
    #[serde(default)]
    pub description: String,
    /// Source chunk ids.
    #[serde(default)]
    pub source_ids: Vec<String>,
    /// Source path.
    #[serde(default)]
    pub file_path: String,
    /// Validity window.
    #[serde(default)]
    pub window: Window,
}

/// A stored relation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StoredRelation {
    /// Source entity.
    pub src: String,
    /// Target entity.
    pub tgt: String,
    /// Owning document id, when the record came from a document.
    #[serde(default)]
    pub document_id: Option<String>,
    /// Description.
    #[serde(default)]
    pub description: String,
    /// Keywords.
    #[serde(default)]
    pub keywords: String,
    /// Weight.
    #[serde(default = "one")]
    pub weight: f64,
    /// Source chunk ids.
    #[serde(default)]
    pub source_ids: Vec<String>,
    /// Source path.
    #[serde(default)]
    pub file_path: String,
    /// Validity window.
    #[serde(default)]
    pub window: Window,
}

/// Which store a vector belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VectorKind {
    /// Entity vector.
    Entity,
    /// Relation vector.
    Relation,
    /// Chunk vector.
    Chunk,
}

/// One stored embedding.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VectorRecord {
    /// Store the vector belongs to.
    pub kind: VectorKind,
    /// Entity name, relation id or chunk id.
    pub id: String,
    /// Embedding values.
    pub vector: Vec<f32>,
}

/// Largest asset kept base64-inline in the record payload.
///
/// A bigger image moves to the workspace blob store (a `blobs/<id>` file or a
/// `rustrag_asset_blobs` row), and its record keeps only metadata. The inline
/// form stays for small icons so a workspace with a handful of logos remains a
/// single readable JSONL file.
pub const ASSET_INLINE_LIMIT: usize = 64 * 1024;

/// One binary asset (an image extracted from a document).
///
/// Assets are content-addressed: `id` is the MD5 of the original bytes, so the
/// same image in two documents is stored once. Small bytes travel base64-encoded
/// in `data`; a large asset has an empty `data` and its bytes live in the
/// workspace blob store, addressed by the same `id`. [`AssetRecord::bytes`]
/// decodes only the inline form — use
/// [`Workspace::asset_bytes`](crate::store::Workspace::asset_bytes) for both.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AssetRecord {
    /// Content id: MD5 hex of the original bytes.
    pub id: String,
    /// MIME type (`image/png`, `image/jpeg`, …).
    pub mime: String,
    /// Original media path or file name.
    #[serde(default)]
    pub file_name: String,
    /// Alternative text or caption from the source document.
    #[serde(default)]
    pub alt: String,
    /// Description produced by the optional vision model.
    #[serde(default)]
    pub description: String,
    /// Binding that produced `description` (`openai:qwen2.5-vl`, …).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description_binding: Option<String>,
    /// Decoded size in bytes.
    #[serde(default)]
    pub size: usize,
    /// Original bytes, base64-encoded.
    #[serde(default)]
    pub data: String,
    /// Documents that reference the asset.
    #[serde(default)]
    pub document_ids: Vec<String>,
}

impl AssetRecord {
    /// Build a content-addressed record from raw bytes.
    pub fn from_bytes(bytes: &[u8], mime: &str, file_name: &str, alt: &str) -> Self {
        Self {
            id: md5_hex(bytes),
            mime: mime.to_string(),
            file_name: file_name.to_string(),
            alt: alt.to_string(),
            description: String::new(),
            description_binding: None,
            size: bytes.len(),
            data: BASE64.encode(bytes),
            document_ids: Vec::new(),
        }
    }

    /// Decode the inline bytes.
    ///
    /// An asset above [`ASSET_INLINE_LIMIT`] has no inline bytes after a save;
    /// [`Workspace::asset_bytes`](crate::store::Workspace::asset_bytes) reads
    /// both forms.
    ///
    /// # Errors
    ///
    /// The stored base64 is corrupt.
    pub fn bytes(&self) -> Result<Vec<u8>> {
        BASE64.decode(self.data.as_bytes()).map_err(|error| {
            Error::Message(format!("asset {} is not valid base64: {error}", self.id))
        })
    }

    /// True when the bytes live in the blob store rather than in `data`.
    pub fn is_blob_backed(&self) -> bool {
        self.data.is_empty() && self.size > 0
    }

    /// Replace the inline bytes, keeping `data` and `size` consistent.
    ///
    /// Used when a workspace is published to another backend: the target save
    /// needs the bytes to create its own blob store entry.
    pub fn set_bytes(&mut self, bytes: &[u8]) {
        self.size = bytes.len();
        self.data = BASE64.encode(bytes);
    }
}

impl StoredChunk {
    /// Documents that contain this chunk, including the legacy owner field.
    pub fn owners(&self) -> Vec<&str> {
        if self.document_ids.is_empty() {
            vec![self.document_id.as_str()]
        } else {
            self.document_ids.iter().map(String::as_str).collect()
        }
    }

    /// Convert to the retrieval chunk passed to `retrieve`.
    pub fn to_chunk(&self) -> Chunk {
        Chunk {
            id: self.id.clone(),
            content: self.content.clone(),
            file_path: self.file_path.clone(),
            created_at: None,
            content_headings: self.content_headings.clone(),
        }
    }
}

impl StoredEntity {
    /// Convert to the retrieval entity.
    pub fn to_entity(&self) -> Entity {
        Entity {
            name: self.name.clone(),
            entity_type: self.entity_type.clone(),
            description: self.description.clone(),
            source_ids: self.source_ids.clone(),
            file_path: self.file_path.clone(),
            created_at: None,
        }
    }
}

impl StoredRelation {
    /// Convert to the retrieval relation.
    pub fn to_relation(&self) -> Relation {
        Relation {
            src: self.src.clone(),
            tgt: self.tgt.clone(),
            description: self.description.clone(),
            keywords: self.keywords.clone(),
            weight: self.weight,
            source_ids: self.source_ids.clone(),
            file_path: self.file_path.clone(),
            created_at: None,
        }
    }
}

fn one() -> f64 {
    1.0
}
