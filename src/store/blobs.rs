//! Content-addressed blob store for image assets.
//!
//! A large image is not written into `assets.jsonl` or the `rustrag_assets`
//! JSONB payload: its bytes live in a blob addressed by the asset id (the MD5
//! of those bytes). A file workspace keeps them under `<root>/blobs/<id>`;
//! PostgreSQL keeps them in `rustrag_asset_blobs`. The record itself stores only
//! metadata, so a save never rewrites megabytes of base64.
//!
//! Blobs are immutable: the id is derived from the content, so an existing
//! file/row is never replaced with different bytes. Writing is idempotent and
//! safe to repeat. A file workspace removes blobs no record refers to after a
//! committed save; the PostgreSQL save drops orphan rows in the same
//! transaction.

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

use crate::edition::Date;
use crate::error::{Error, Result};
use crate::store::records::{AssetRecord, ASSET_INLINE_LIMIT};
use crate::store::workspace::Workspace;

/// Directory name for blobs under a file workspace root.
pub(super) const BLOB_DIR: &str = "blobs";

/// Records to persist plus the blob bytes a save must write.
pub(super) struct PersistedAssets {
    pub(super) records: Vec<AssetRecord>,
    pub(super) blobs: Vec<(String, Vec<u8>)>,
}

impl Workspace {
    /// Bytes of one asset, from the inline record or the blob store.
    ///
    /// # Errors
    ///
    /// An unknown asset, corrupt inline base64, a missing blob file/row, or a
    /// store failure.
    pub fn asset_bytes(&self, id: &str) -> Result<Vec<u8>> {
        let asset = self
            .asset(id)
            .ok_or_else(|| Error::Message(format!("asset not found: {id}")))?;
        if !asset.data.is_empty() {
            return asset.bytes();
        }
        if asset.size == 0 {
            return Ok(Vec::new());
        }
        if let Some(store) = &self.postgres {
            return store
                .asset_bytes(id)?
                .ok_or_else(|| Error::Message(format!("asset {id} has no stored bytes")));
        }
        let path = self.blob_path(id)?;
        fs::read(&path).map_err(|error| {
            Error::Message(format!(
                "cannot read asset {id} from the blob store: {error}"
            ))
        })
    }

    /// File path of one blob; validates the id so it cannot escape `blobs/`.
    pub(super) fn blob_path(&self, id: &str) -> Result<PathBuf> {
        if id.len() != 32 || !id.chars().all(|character| character.is_ascii_hexdigit()) {
            return Err(Error::Message(format!("invalid asset id: {id}")));
        }
        Ok(self.root.join(BLOB_DIR).join(id))
    }

    /// Records to persist plus the blob bytes only this save has to write.
    ///
    /// An asset below [`ASSET_INLINE_LIMIT`] stays inline. A larger one is
    /// returned with `data` cleared; the bytes are returned only when the
    /// in-memory record still has them (a fresh asset or a legacy inline one).
    /// A record loaded from a previous save already has its blob on disk/in the
    /// table and contributes no write.
    pub(super) fn persisted_assets(&self) -> Result<PersistedAssets> {
        let mut records = Vec::with_capacity(self.assets.len());
        let mut blobs = Vec::new();
        for asset in &self.assets {
            // A record that already lost `data` stays blob-backed whatever the
            // current threshold is; otherwise shrinking the threshold later
            // would silently drop its bytes from the payload and the blob GC.
            let keep_blob = asset.is_blob_backed() || asset.size > ASSET_INLINE_LIMIT;
            if !keep_blob {
                records.push(asset.clone());
                continue;
            }
            let mut stored = asset.clone();
            stored.data.clear();
            records.push(stored);
            if !asset.data.is_empty() {
                blobs.push((asset.id.clone(), asset.bytes()?));
            }
        }
        Ok(PersistedAssets { records, blobs })
    }

    /// Write new blob files; existing ones are immutable and skipped.
    pub(super) fn write_asset_blobs(&self, blobs: &[(String, Vec<u8>)]) -> Result<()> {
        if blobs.is_empty() {
            return Ok(());
        }
        fs::create_dir_all(self.root.join(BLOB_DIR))?;
        for (id, bytes) in blobs {
            let path = self.blob_path(id)?;
            if path.exists() {
                continue;
            }
            crate::store::persist::write_atomic(&path, bytes)?;
        }
        Ok(())
    }

    /// Remove blob files no record refers to.
    ///
    /// Runs after the `meta.json` commit, so a crash can only leave an orphan
    /// that the next save removes. Any I/O problem is ignored: the workspace is
    /// already committed and must not fail because a temporary file is locked.
    pub(super) fn collect_blob_garbage(&self) {
        let directory = self.root.join(BLOB_DIR);
        let Ok(entries) = fs::read_dir(&directory) else {
            return;
        };
        let live: HashSet<&str> = self.assets.iter().map(|asset| asset.id.as_str()).collect();
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            let is_id =
                name.len() == 32 && name.chars().all(|character| character.is_ascii_hexdigit());
            if is_id && !live.contains(name) {
                let _ = fs::remove_file(entry.path());
            }
        }
    }

    /// Assets visible on `as_of`, in insertion order.
    ///
    /// An asset inherits its validity from the document that references it: it
    /// is visible while at least one owner is in force. An owner-less asset
    /// (only possible through a manual record) is always visible.
    pub fn visible_assets(&self, as_of: Date) -> Vec<&AssetRecord> {
        self.assets
            .iter()
            .filter(|asset| self.asset_is_visible(asset, as_of))
            .collect()
    }

    /// One asset when at least one owner document is in force on `as_of`.
    pub fn visible_asset(&self, id: &str, as_of: Date) -> Option<&AssetRecord> {
        self.asset(id)
            .filter(|asset| self.asset_is_visible(asset, as_of))
    }

    fn asset_is_visible(&self, asset: &AssetRecord, as_of: Date) -> bool {
        if asset.document_ids.is_empty() {
            return true;
        }
        asset.document_ids.iter().any(|id| {
            self.documents
                .iter()
                .any(|document| &document.id == id && document.window.is_valid_on(as_of))
        })
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use crate::store::records::{DocumentRecord, ASSET_INLINE_LIMIT};

    use super::*;

    fn temp_root(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "rustrag-blobs-{}-{label}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        root
    }

    fn document(id: &str, from: Option<&str>, to: Option<&str>) -> DocumentRecord {
        DocumentRecord {
            id: id.to_string(),
            source: format!("{id}.txt"),
            window: crate::store::records::Window {
                valid_from: from.map(|date| Date::parse(date).unwrap()),
                valid_to: to.map(|date| Date::parse(date).unwrap()),
            },
            ..DocumentRecord::default()
        }
    }

    #[test]
    fn large_asset_moves_to_the_blob_store_and_survives_a_reopen() {
        let root = temp_root("roundtrip");
        let mut workspace = Workspace::create(&root).unwrap();
        let bytes = vec![0xA5u8; ASSET_INLINE_LIMIT + 17];
        let asset = AssetRecord::from_bytes(&bytes, "image/png", "big.png", "схема");
        let small = AssetRecord::from_bytes(b"tiny", "image/png", "small.png", "значок");
        workspace.add_assets(vec![asset.clone(), small.clone()], "doc-1");
        workspace.save().unwrap();

        let record_file = workspace.data_dir().join("assets.jsonl");
        let text = fs::read_to_string(&record_file).unwrap();
        assert!(
            !text.contains(&asset.data),
            "the big bytes must not stay in JSONL"
        );
        assert!(text.contains(&small.data), "a small asset stays inline");

        let blob = root.join(BLOB_DIR).join(&asset.id);
        assert_eq!(fs::read(&blob).unwrap(), bytes);

        let reopened = Workspace::open(&root).unwrap();
        let stored = reopened.asset(&asset.id).unwrap();
        assert!(stored.is_blob_backed());
        assert!(stored.data.is_empty());
        assert_eq!(reopened.asset_bytes(&asset.id).unwrap(), bytes);
        assert_eq!(reopened.asset_bytes(&small.id).unwrap(), b"tiny");

        drop(reopened);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_removed_asset_also_removes_its_blob() {
        let root = temp_root("gc");
        let mut workspace = Workspace::create(&root).unwrap();
        let bytes = vec![1u8; ASSET_INLINE_LIMIT + 1];
        let asset = AssetRecord::from_bytes(&bytes, "image/jpeg", "scan.jpg", "");
        workspace.add_assets(vec![asset.clone()], "doc-1");
        workspace.save().unwrap();
        assert!(root.join(BLOB_DIR).join(&asset.id).exists());

        workspace.assets.clear();
        workspace.save().unwrap();
        assert!(!root.join(BLOB_DIR).join(&asset.id).exists());

        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn date_filter_uses_the_owner_document_window() {
        let root = temp_root("window");
        let mut workspace = Workspace::create(&root).unwrap();
        workspace
            .add_document(
                document("doc-old", Some("2010-01-01"), None),
                vec![],
                vec![],
                vec![],
                vec![],
            )
            .unwrap();
        workspace
            .add_document(
                document("doc-new", Some("2020-01-01"), None),
                vec![],
                vec![],
                vec![],
                vec![],
            )
            .unwrap();
        // Both documents share the same image; the asset is visible while either
        // edition is in force.
        let shared = AssetRecord::from_bytes(b"shared", "image/png", "shared.png", "");
        workspace.add_assets(vec![shared.clone()], "doc-old");
        workspace.add_assets(vec![shared.clone()], "doc-new");

        let old = Date::parse("2015-06-01").unwrap();
        let new = Date::parse("2021-06-01").unwrap();
        assert!(workspace.visible_asset(&shared.id, old).is_some());
        assert_eq!(workspace.visible_assets(old).len(), 1);
        assert_eq!(workspace.visible_assets(new).len(), 1);

        // A document that closes its window hides the asset from later dates.
        let closed = AssetRecord::from_bytes(b"closed", "image/png", "closed.png", "");
        workspace.add_assets(vec![closed.clone()], "doc-old");
        {
            let doc = workspace
                .documents
                .iter_mut()
                .find(|doc| doc.id == "doc-old")
                .unwrap();
            doc.window.valid_to = Some(Date::parse("2016-01-01").unwrap());
        }
        assert!(workspace.visible_asset(&closed.id, old).is_some());
        assert!(workspace.visible_asset(&closed.id, new).is_none());

        fs::remove_dir_all(&root).unwrap();
    }
}
