//! Cached read-only views for date-filtered queries.
//!
//! Opening a visible view reads every record in force for one date and starts a
//! store worker, so the API keeps the view until the workspace is written.
//! Invalidation happens when the write guard is dropped, after `save`, and is
//! guarded by an epoch: a view whose read overlapped the write is never cached.
//! Without the epoch a reader could load the old transaction, finish after the
//! invalidation and leave a stale view behind.
//!
//! A write by another process (`rustrag-reindex` next to a query server) is not
//! seen by these invalidations. [`Freshness`] covers it: the server compares the
//! workspace's save stamp from time to time and drops every cache when it moved.

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::sync::{OnceCell, OwnedRwLockReadGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

use super::error::ApiError;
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

/// Immutable workspace views keyed by `(workspace, K)`.
///
/// `K` is the date of a date-filtered view; the approximate cache uses
/// `Option<Date>`, where `None` is a view of every edition.
pub(crate) struct VisibleCache<K = Date> {
    epoch: AtomicU64,
    inner: Mutex<Inner<K>>,
}

/// A view being opened: the epoch it started in and the cell its waiters share.
type Pending = (u64, Arc<OnceCell<Arc<Workspace>>>);

struct Inner<K> {
    views: HashMap<(String, K), Arc<Workspace>>,
    order: VecDeque<(String, K)>,
    loading: HashMap<(String, K), Pending>,
}

impl<K> Default for Inner<K> {
    fn default() -> Self {
        Self {
            views: HashMap::new(),
            order: VecDeque::new(),
            loading: HashMap::new(),
        }
    }
}

impl<K: Clone + Eq + Hash> VisibleCache<K> {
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
    pub(crate) fn get(&self, name: &str, date: K) -> Option<Arc<Workspace>> {
        let mut inner = self.lock();
        let key = (name.to_string(), date);
        let view = inner.views.get(&key).cloned()?;
        inner.touch(&key);
        Some(view)
    }

    /// Return the cached view or open it once.
    ///
    /// Opening reads a corpus-sized record set, so it runs on the blocking pool
    /// and concurrent misses on one key share a single `open`. A request that
    /// starts after a write never joins a load that began before it: pending
    /// loads are tied to the epoch they started in. A failed open is not
    /// shared; the next waiter tries again.
    pub(crate) async fn get_or_open(
        &self,
        name: &str,
        date: K,
        open: impl FnOnce() -> crate::Result<Workspace> + Send + 'static,
    ) -> Result<Arc<Workspace>, ApiError> {
        if let Some(view) = self.get(name, date.clone()) {
            return Ok(view);
        }
        let key = (name.to_string(), date);
        let epoch = self.epoch();
        let cell = {
            let mut inner = self.lock();
            match inner.loading.get(&key) {
                Some((started, cell)) if *started == epoch => cell.clone(),
                _ => {
                    let cell = Arc::new(OnceCell::new());
                    inner.loading.insert(key.clone(), (epoch, cell.clone()));
                    cell
                }
            }
        };
        let result = cell
            .get_or_try_init(|| async move {
                tokio::task::spawn_blocking(open)
                    .await
                    .map_err(|error| ApiError::internal(format!("workspace open failed: {error}")))?
                    .map(Arc::new)
                    .map_err(ApiError::from)
            })
            .await
            .cloned();
        if let Ok(view) = &result {
            // Cache before dropping the pending entry, so a request arriving in
            // between finds one of the two.
            self.insert_if_unchanged(key.0.clone(), key.1.clone(), view.clone(), epoch);
        }
        let mut inner = self.lock();
        if inner
            .loading
            .get(&key)
            .is_some_and(|(_, pending)| Arc::ptr_eq(pending, &cell))
        {
            inner.loading.remove(&key);
        }
        result
    }

    /// Insert a view unless a write happened since `epoch` was read.
    ///
    /// Returns `true` when the view was cached. A view read while a save was
    /// running must not be kept: its snapshot may predate that save.
    pub(crate) fn insert_if_unchanged(
        &self,
        name: String,
        date: K,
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
        inner.loading.retain(|(workspace, _), _| workspace != name);
        // Bump while holding the lock so a concurrent reader either sees the
        // emptied map or the new epoch at insert time, never an old view.
        self.epoch.fetch_add(1, Ordering::SeqCst);
    }

    /// Number of cached views.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.lock().views.len()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner<K>> {
        // A panic while holding the lock cannot leave a half-updated map: the
        // operations below are a single insert/remove/retain. Recovering the
        // guard keeps the server alive instead of poisoning every later query.
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl<K: Eq> Inner<K> {
    fn touch(&mut self, key: &(String, K)) {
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

/// How long a workspace's save stamp is trusted before it is read again.
pub(crate) const FRESHNESS_TTL: Duration = Duration::from_secs(2);

/// The save stamp of each workspace as last read, and when.
///
/// A stamp changes whenever any process saves the workspace. Reading it is a
/// small file or row read, so it is polled at most once per `ttl` and workspace.
pub(crate) struct Freshness {
    ttl: Duration,
    seen: Mutex<HashMap<String, Seen>>,
}

struct Seen {
    read_at: Instant,
    stamp: Option<String>,
}

impl Freshness {
    pub(crate) fn new(ttl: Duration) -> Self {
        Self {
            ttl,
            seen: Mutex::new(HashMap::new()),
        }
    }

    /// True when the stamp of `name` should be read now.
    ///
    /// The caller that gets `true` owns the read: the next `ttl` is reserved at
    /// once, so concurrent requests do not all read it.
    pub(crate) fn due(&self, name: &str) -> bool {
        let mut seen = self.lock();
        let now = Instant::now();
        match seen.get_mut(name) {
            Some(entry) if now.duration_since(entry.read_at) < self.ttl => false,
            Some(entry) => {
                entry.read_at = now;
                true
            }
            None => {
                seen.insert(
                    name.to_string(),
                    Seen {
                        read_at: now,
                        stamp: None,
                    },
                );
                true
            }
        }
    }

    /// Record a stamp; `true` when it replaces a different one.
    ///
    /// The first stamp seen after [`Freshness::forget`] is a baseline, not a
    /// change.
    pub(crate) fn record(&self, name: &str, stamp: String) -> bool {
        let mut seen = self.lock();
        let entry = seen.entry(name.to_string()).or_insert(Seen {
            read_at: Instant::now(),
            stamp: None,
        });
        entry
            .stamp
            .replace(stamp.clone())
            .is_some_and(|old| old != stamp)
    }

    /// Make the next stamp read of `name` a baseline, not a change.
    ///
    /// Called after this process saved the workspace: its own save moves the
    /// stamp and is not news. The baseline is read when the interval ends, not
    /// at once, so a save does not make the next request wait for a read.
    pub(crate) fn forget(&self, name: &str) {
        self.lock().insert(
            name.to_string(),
            Seen {
                read_at: Instant::now(),
                stamp: None,
            },
        );
    }

    /// Stop tracking `name` (it failed to read, or is gone).
    pub(crate) fn drop_entry(&self, name: &str) {
        self.lock().remove(name);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, Seen>> {
        self.seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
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
    ann_visible: Arc<AnnCache>,
    snapshots: Arc<SnapshotCache>,
    freshness: Arc<Freshness>,
}

/// Approximate views; `None` is the view of every edition.
pub(crate) type AnnCache = VisibleCache<Option<Date>>;

impl WorkspaceHandle {
    pub(crate) fn new(
        name: String,
        workspace: Workspace,
        visible: Arc<VisibleCache>,
        ann_visible: Arc<AnnCache>,
        snapshots: Arc<SnapshotCache>,
        freshness: Arc<Freshness>,
    ) -> Self {
        Self {
            name,
            inner: Arc::new(RwLock::new(workspace)),
            visible,
            ann_visible,
            snapshots,
            freshness,
        }
    }

    pub(crate) async fn read(&self) -> RwLockReadGuard<'_, Workspace> {
        self.inner.read().await
    }

    /// Read guard that can be moved to the blocking pool.
    pub(crate) async fn read_owned(&self) -> OwnedRwLockReadGuard<Workspace> {
        self.inner.clone().read_owned().await
    }

    /// Take the write lock; dropping the guard invalidates every cached view.
    pub(crate) async fn write(&self) -> WorkspaceWriteGuard<'_> {
        WorkspaceWriteGuard {
            inner: self.inner.write().await,
            name: &self.name,
            visible: &self.visible,
            ann_visible: &self.ann_visible,
            snapshots: &self.snapshots,
            freshness: &self.freshness,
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
    ann_visible: &'a AnnCache,
    snapshots: &'a SnapshotCache,
    freshness: &'a Freshness,
}

impl Deref for WorkspaceWriteGuard<'_> {
    type Target = Workspace;

    fn deref(&self) -> &Workspace {
        &self.inner
    }
}

impl WorkspaceWriteGuard<'_> {
    /// Write the workspace without stopping the async worker.
    ///
    /// Shadows [`Workspace::save`]: a generation write or a database commit
    /// takes long enough that every other task on this worker would wait.
    pub(crate) fn save(&mut self) -> crate::Result<()> {
        crate::blocking::off_worker(|| self.inner.save())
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
        self.freshness.forget(self.name);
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
        let (cache, view) = cache_with_view("legal", &root);
        let cache = Arc::new(cache);
        let workspace = WorkspaceRegistry::new(&root)
            .unwrap()
            .open("legal")
            .unwrap();
        let snapshots = Arc::new(SnapshotCache::new());
        let ann = Arc::new(AnnCache::new());
        ann.insert_if_unchanged("legal".to_string(), None, view, ann.epoch());
        let handle = WorkspaceHandle::new(
            "legal".to_string(),
            workspace,
            cache.clone(),
            ann.clone(),
            snapshots.clone(),
            Arc::new(Freshness::new(FRESHNESS_TTL)),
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
        assert!(ann.get("legal", None).is_none());
        assert_eq!(snapshots.len(), 0);
        let _ = fs::remove_dir_all(&root);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_misses_share_one_open() {
        let root = temp_root("single-flight");
        WorkspaceRegistry::new(&root)
            .unwrap()
            .create("legal")
            .unwrap();
        let cache = Arc::new(AnnCache::new());
        let opens = Arc::new(AtomicU64::new(0));
        let mut tasks = Vec::new();
        for _ in 0..8 {
            let cache = cache.clone();
            let opens = opens.clone();
            let root = root.clone();
            tasks.push(tokio::spawn(async move {
                cache
                    .get_or_open("legal", None, move || {
                        opens.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(50));
                        WorkspaceRegistry::new(&root).unwrap().open("legal")
                    })
                    .await
                    .ok()
                    .unwrap()
            }));
        }
        let mut views = Vec::new();
        for task in tasks {
            views.push(task.await.unwrap());
        }
        assert_eq!(opens.load(Ordering::SeqCst), 1);
        assert!(views.iter().all(|view| Arc::ptr_eq(view, &views[0])));
        assert!(cache.lock().loading.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_failed_open_is_retried_and_a_write_starts_a_new_load() {
        let root = temp_root("retry");
        WorkspaceRegistry::new(&root)
            .unwrap()
            .create("legal")
            .unwrap();
        let cache = AnnCache::new();
        let failed = cache
            .get_or_open("legal", None, || Err(crate::Error::Message("down".into())))
            .await;
        assert!(failed.is_err());
        assert!(cache.get("legal", None).is_none());

        let open = |root: PathBuf| move || WorkspaceRegistry::new(&root).unwrap().open("legal");
        let first = cache
            .get_or_open("legal", None, open(root.clone()))
            .await
            .ok()
            .unwrap();
        let again = cache
            .get_or_open("legal", None, || panic!("cached view must be reused"))
            .await
            .ok()
            .unwrap();
        assert!(Arc::ptr_eq(&first, &again));

        cache.invalidate("legal");
        let fresh = cache
            .get_or_open("legal", None, open(root.clone()))
            .await
            .ok()
            .unwrap();
        assert!(!Arc::ptr_eq(&first, &fresh));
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
