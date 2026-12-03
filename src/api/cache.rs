//! Cached read-only views for date-filtered queries.
//!
//! Opening a visible view reads every record in force for one date and starts a
//! store worker, so the API keeps the view until the workspace is written.
//! Invalidation happens when the write guard is dropped, after `save`, and is
//! guarded by an epoch: a view whose read overlapped the write is never cached.
//! Without the epoch a reader could load the old transaction, finish after the
//! invalidation and leave a stale view behind.
//!
//! The cache is in-process: a write from another process is not observed, just
//! like the cached writable workspace. `serve` assumes a single writer.

use std::collections::{HashMap, VecDeque};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tokio::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::edition::Date;
use crate::store::{Snapshot, Workspace};

/// Views kept per process; the least recently used is evicted first.
///
/// Every view owns its store worker (two pool connections at most), so the cap
/// bounds both memory and database connections, not just the hash table.
const MAX_VIEWS: usize = 8;

/// Retrieval snapshots kept per process. A snapshot copies the visible records
/// and their vectors, so the cap is deliberately smaller than the view cache.
const MAX_SNAPSHOTS: usize = 4;

/// Date-filtered, immutable workspace views keyed by `(workspace, date)`.
pub(crate) struct VisibleCache {
    epoch: AtomicU64,
    inner: Mutex<Inner>,
}

#[derive(Default)]
struct Inner {
    views: HashMap<(String, Date), Arc<Workspace>>,
    order: VecDeque<(String, Date)>,
}

impl VisibleCache {
    pub(crate) fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
            inner: Mutex::new(Inner::default()),
        }
    }

    /// Current invalidation epoch. Read it before opening a view.
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    /// Return a cached view and mark it most recently used.
    pub(crate) fn get(&self, name: &str, date: Date) -> Option<Arc<Workspace>> {
        let mut inner = self.lock();
        let key = (name.to_string(), date);
        let view = inner.views.get(&key).cloned()?;
        inner.touch(&key);
        Some(view)
    }

    /// Insert a view unless a write happened since `epoch` was read.
    ///
    /// Returns `true` when the view was cached. A view read while a save was
    /// running must not be kept: its snapshot may predate that save.
    pub(crate) fn insert_if_unchanged(
        &self,
        name: String,
        date: Date,
        view: Arc<Workspace>,
        epoch: u64,
    ) -> bool {
        if self.epoch() != epoch {
            return false;
        }
        let mut inner = self.lock();
        if self.epoch() != epoch {
            return false;
        }
        let key = (name, date);
        if inner.views.insert(key.clone(), view).is_none() {
            inner.order.push_back(key);
        } else {
            inner.touch(&key);
        }
        while inner.views.len() > MAX_VIEWS {
            let Some(oldest) = inner.order.pop_front() else {
                break;
            };
            inner.views.remove(&oldest);
        }
        true
    }

    /// Drop every cached date of one workspace and advance the epoch.
    pub(crate) fn invalidate(&self, name: &str) {
        let mut inner = self.lock();
        inner.views.retain(|(workspace, _), _| workspace != name);
        inner.order.retain(|(workspace, _)| workspace != name);
        // Bump while holding the lock so a concurrent reader either sees the
        // emptied map or the new epoch at insert time, never an old view.
        self.epoch.fetch_add(1, Ordering::SeqCst);
    }

    /// Number of cached views.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.lock().views.len()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        // A panic while holding the lock cannot leave a half-updated map: the
        // operations below are a single insert/remove/retain. Recovering the
        // guard keeps the server alive instead of poisoning every later query.
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl Inner {
    fn touch(&mut self, key: &(String, Date)) {
        if let Some(position) = self.order.iter().position(|existing| existing == key) {
            if let Some(key) = self.order.remove(position) {
                self.order.push_back(key);
            }
        }
    }
}

/// Retrieval snapshots keyed by `(workspace, date, threshold bits)`.
///
/// Building a snapshot clones every visible record and vector and rebuilds the
/// graph and vector indexes. The scoped API and WebUI issue many queries for
/// the same date, so the snapshot is reused until the workspace is written.
pub(crate) struct SnapshotCache {
    epoch: AtomicU64,
    inner: Mutex<SnapshotInner>,
}

type SnapshotKey = (String, Date, u32);

#[derive(Default)]
struct SnapshotInner {
    snapshots: HashMap<SnapshotKey, Arc<Snapshot>>,
    order: VecDeque<SnapshotKey>,
}

impl SnapshotCache {
    pub(crate) fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
            inner: Mutex::new(SnapshotInner::default()),
        }
    }

    /// Return the cached snapshot or build it.
    ///
    /// `build` runs without the cache lock, so a slow snapshot does not block
    /// other workspaces. If a write happens meanwhile, the fresh snapshot is
    /// returned but not cached (the epoch changed).
    pub(crate) fn get_or_build(
        &self,
        name: &str,
        date: Date,
        threshold: f32,
        build: impl FnOnce() -> Snapshot,
    ) -> Arc<Snapshot> {
        let key = (name.to_string(), date, threshold.to_bits());
        if let Some(snapshot) = self.get(&key) {
            return snapshot;
        }
        let epoch = self.epoch.load(Ordering::SeqCst);
        let snapshot = Arc::new(build());
        self.insert_if_unchanged(key, snapshot.clone(), epoch);
        snapshot
    }

    fn get(&self, key: &SnapshotKey) -> Option<Arc<Snapshot>> {
        let mut inner = self.lock();
        let snapshot = inner.snapshots.get(key).cloned()?;
        if let Some(position) = inner.order.iter().position(|existing| existing == key) {
            if let Some(key) = inner.order.remove(position) {
                inner.order.push_back(key);
            }
        }
        Some(snapshot)
    }

    fn insert_if_unchanged(&self, key: SnapshotKey, snapshot: Arc<Snapshot>, epoch: u64) -> bool {
        let mut inner = self.lock();
        if self.epoch.load(Ordering::SeqCst) != epoch {
            return false;
        }
        if inner.snapshots.insert(key.clone(), snapshot).is_none() {
            inner.order.push_back(key);
        } else if let Some(position) = inner.order.iter().position(|existing| existing == &key) {
            if let Some(key) = inner.order.remove(position) {
                inner.order.push_back(key);
            }
        }
        while inner.snapshots.len() > MAX_SNAPSHOTS {
            let Some(oldest) = inner.order.pop_front() else {
                break;
            };
            inner.snapshots.remove(&oldest);
        }
        true
    }

    /// Drop every cached snapshot of one workspace and advance the epoch.
    pub(crate) fn invalidate(&self, name: &str) {
        let mut inner = self.lock();
        inner
            .snapshots
            .retain(|(workspace, _, _), _| workspace != name);
        inner.order.retain(|(workspace, _, _)| workspace != name);
        self.epoch.fetch_add(1, Ordering::SeqCst);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, SnapshotInner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Number of cached snapshots.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.lock().snapshots.len()
    }
}

/// A writable workspace handle that drops cached views after every write.
///
/// The invalidation lives in the guard's `Drop`, not in the handler: a save can
/// fail, panic or be forgotten, and a stale edition is worse than a cold cache.
pub(crate) struct WorkspaceHandle {
    name: String,
    inner: Arc<RwLock<Workspace>>,
    visible: Arc<VisibleCache>,
    ann_visible: Arc<VisibleCache>,
    snapshots: Arc<SnapshotCache>,
}

impl WorkspaceHandle {
    pub(crate) fn new(
        name: String,
        workspace: Workspace,
        visible: Arc<VisibleCache>,
        ann_visible: Arc<VisibleCache>,
        snapshots: Arc<SnapshotCache>,
    ) -> Self {
        Self {
            name,
            inner: Arc::new(RwLock::new(workspace)),
            visible,
            ann_visible,
            snapshots,
        }
    }

    pub(crate) async fn read(&self) -> RwLockReadGuard<'_, Workspace> {
        self.inner.read().await
    }

    /// Take the write lock; dropping the guard invalidates every cached view.
    pub(crate) async fn write(&self) -> WorkspaceWriteGuard<'_> {
        WorkspaceWriteGuard {
            inner: self.inner.write().await,
            name: &self.name,
            visible: &self.visible,
            ann_visible: &self.ann_visible,
            snapshots: &self.snapshots,
        }
    }

    /// Take the write lock for a status-only update.
    ///
    /// A document status is not part of retrieval: chunks, graph, vectors and
    /// their windows are unchanged, so the visible views and snapshots stay
    /// valid. The worker uses this for `pending`/`processing`/`failed`; the
    /// commit that actually writes records goes through [`WorkspaceHandle::write`].
    pub(crate) async fn status_write(&self) -> RwLockWriteGuard<'_, Workspace> {
        self.inner.write().await
    }
}

/// Write access to one workspace; invalidates views and snapshots when dropped.
pub(crate) struct WorkspaceWriteGuard<'a> {
    inner: RwLockWriteGuard<'a, Workspace>,
    name: &'a str,
    visible: &'a VisibleCache,
    ann_visible: &'a VisibleCache,
    snapshots: &'a SnapshotCache,
}

impl Deref for WorkspaceWriteGuard<'_> {
    type Target = Workspace;

    fn deref(&self) -> &Workspace {
        &self.inner
    }
}

impl DerefMut for WorkspaceWriteGuard<'_> {
    fn deref_mut(&mut self) -> &mut Workspace {
        &mut self.inner
    }
}

impl Drop for WorkspaceWriteGuard<'_> {
    fn drop(&mut self) {
        self.visible.invalidate(self.name);
        self.ann_visible.invalidate(self.name);
        self.snapshots.invalidate(self.name);
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;
    use crate::store::WorkspaceRegistry;

    fn temp_root(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "rustrag-cache-{}-{name}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        root
    }

    fn date(value: &str) -> Date {
        Date::parse(value).unwrap()
    }

    fn cache_with_view(name: &str, root: &PathBuf) -> (VisibleCache, Arc<Workspace>) {
        let registry = WorkspaceRegistry::new(root).unwrap();
        let view = Arc::new(registry.create("legal").unwrap());
        let cache = VisibleCache::new();
        cache.insert_if_unchanged(
            name.to_string(),
            date("2021-01-01"),
            view.clone(),
            cache.epoch(),
        );
        (cache, view)
    }

    #[test]
    fn views_are_reused_and_invalidated_by_workspace() {
        let root = temp_root("reuse");
        let registry = WorkspaceRegistry::new(&root).unwrap();
        let workspace = registry.create("legal").unwrap();
        let cache = VisibleCache::new();
        let view = Arc::new(workspace);
        cache.insert_if_unchanged(
            "legal".to_string(),
            date("2021-01-01"),
            view.clone(),
            cache.epoch(),
        );
        cache.insert_if_unchanged(
            "legal".to_string(),
            date("2022-01-01"),
            view.clone(),
            cache.epoch(),
        );
        cache.insert_if_unchanged(
            "other".to_string(),
            date("2021-01-01"),
            view.clone(),
            cache.epoch(),
        );

        let cached = cache.get("legal", date("2021-01-01")).unwrap();
        assert!(Arc::ptr_eq(&cached, &view));
        assert_eq!(cache.len(), 3);

        cache.invalidate("legal");
        assert!(cache.get("legal", date("2021-01-01")).is_none());
        assert!(cache.get("legal", date("2022-01-01")).is_none());
        assert!(cache.get("other", date("2021-01-01")).is_some());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn the_oldest_view_is_evicted() {
        let root = temp_root("evict");
        let registry = WorkspaceRegistry::new(&root).unwrap();
        let view = Arc::new(registry.create("legal").unwrap());
        let cache = VisibleCache::new();
        for day in 1..=(MAX_VIEWS + 1) {
            let date = date(&format!("2021-01-{day:02}"));
            assert!(cache.insert_if_unchanged(
                "legal".to_string(),
                date,
                view.clone(),
                cache.epoch()
            ));
        }
        assert_eq!(cache.len(), MAX_VIEWS);
        assert!(cache.get("legal", date("2021-01-01")).is_none());
        assert!(cache.get("legal", date("2021-01-02")).is_some());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_view_that_overlapped_a_write_is_not_cached() {
        let root = temp_root("epoch");
        let (cache, view) = cache_with_view("legal", &root);
        let epoch = cache.epoch();
        cache.invalidate("legal");
        assert!(!cache.insert_if_unchanged("legal".to_string(), date("2021-01-01"), view, epoch));
        assert_eq!(cache.len(), 0);
        let _ = fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn dropping_the_write_guard_drops_cached_views() {
        let root = temp_root("write");
        let (cache, _view) = cache_with_view("legal", &root);
        let cache = Arc::new(cache);
        let workspace = WorkspaceRegistry::new(&root)
            .unwrap()
            .open("legal")
            .unwrap();
        let snapshots = Arc::new(SnapshotCache::new());
        let handle = WorkspaceHandle::new(
            "legal".to_string(),
            workspace,
            cache.clone(),
            cache.clone(),
            snapshots.clone(),
        );
        let probe = WorkspaceRegistry::new(&root)
            .unwrap()
            .create("probe")
            .unwrap();
        let snapshot = Arc::new(probe.snapshot(date("2021-01-01"), 0.0));
        snapshots.insert_if_unchanged(
            ("legal".to_string(), date("2021-01-01"), 0.0f32.to_bits()),
            snapshot,
            snapshots.epoch.load(Ordering::SeqCst),
        );
        let guard = handle.write().await;
        assert!(cache.get("legal", date("2021-01-01")).is_some());
        drop(guard);
        assert!(cache.get("legal", date("2021-01-01")).is_none());
        assert_eq!(snapshots.len(), 0);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn snapshots_are_reused_and_invalidated() {
        let root = temp_root("snapshot");
        let registry = WorkspaceRegistry::new(&root).unwrap();
        let workspace = registry.create("legal").unwrap();
        let cache = SnapshotCache::new();
        let day = date("2021-01-01");
        let first = cache.get_or_build("legal", day, 0.0, || workspace.snapshot(day, 0.0));
        let second = cache.get_or_build("legal", day, 0.0, || workspace.snapshot(day, 0.0));
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(cache.len(), 1);
        // A different threshold has a different vector filter.
        let _ = cache.get_or_build("legal", day, 0.5, || workspace.snapshot(day, 0.5));
        assert_eq!(cache.len(), 2);
        cache.invalidate("legal");
        assert_eq!(cache.len(), 0);
        let _ = fs::remove_dir_all(&root);
    }
}
