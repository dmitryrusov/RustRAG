//! Which workspace owns an external store.
//!
//! A Qdrant collection and a graph key are named after the workspace, so two
//! workspaces that end up with the same name (a directory with the same base
//! name under another root, a renamed workspace whose old name is reused) would
//! write into one store, and the second save would delete the first one's
//! points and rows. Every file workspace therefore carries a random id in
//! `meta.json`, and the first save claims each external store for it: the
//! collection records it in its metadata, the graph in `rustrag_graph_state`.
//!
//! A later save by another workspace finds a different id and refuses. A store
//! without a record is taken over only by a workspace that already named it in
//! `meta.json` (stores written before this check existed); a workspace that has
//! never saved to it must find the store empty.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

use crate::error::{Error, Result};

/// Environment variable that lets a save replace the owner record of a store.
///
/// For a store whose record is stale (for example, `meta.json` was restored
/// from a backup that predates the id).
pub(super) const TAKEOVER_ENV: &str = "RUSTRAG_ADOPT_STORES";

/// What a store claim leads to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Claim {
    /// The store already records this workspace as its owner.
    Owned,
    /// The store has no usable record: write this workspace as the owner.
    Stamp,
}

/// Decide whether `owner` may write to a store.
///
/// `recorded` is the owner the store names (`None`: no record), `fresh` says
/// that `meta.json` did not name the store when the workspace was opened, and
/// `holds_data` that the store already has points or rows.
pub(super) fn decide(
    store: &str,
    recorded: Option<&str>,
    owner: &str,
    fresh: bool,
    holds_data: bool,
) -> Result<Claim> {
    let takeover = std::env::var(TAKEOVER_ENV).is_ok_and(|value| value == "1");
    match recorded {
        Some(existing) if existing == owner => Ok(Claim::Owned),
        Some(_) if takeover => Ok(Claim::Stamp),
        Some(existing) => Err(Error::Message(format!(
            "{store} belongs to workspace {existing}, not to {owner}: saving would overwrite \
             its data. Give this workspace another name, or delete {store} if it is stale \
             (set {TAKEOVER_ENV}=1 to take it over)"
        ))),
        None if fresh && holds_data && !takeover => Err(Error::Message(format!(
            "{store} already holds data and has no owner record, but this workspace has \
             never written to it: it would overwrite the data of another workspace. Give \
             this workspace another name, or delete {store} if it is stale (set \
             {TAKEOVER_ENV}=1 to take it over)"
        ))),
        None => Ok(Claim::Stamp),
    }
}

/// The ownership of one open workspace.
pub(super) struct Ownership {
    id: Mutex<String>,
    /// `meta.json` did not name the Qdrant collection when the workspace was opened.
    pub(super) fresh_vectors: bool,
    /// `meta.json` did not name the graph when the workspace was opened.
    pub(super) fresh_graph: bool,
    vectors_claimed: AtomicBool,
    graph_claimed: AtomicBool,
}

impl Ownership {
    pub(super) fn new(id: String, fresh_vectors: bool, fresh_graph: bool) -> Self {
        Self {
            id: Mutex::new(id),
            fresh_vectors,
            fresh_graph,
            vectors_claimed: AtomicBool::new(false),
            graph_claimed: AtomicBool::new(false),
        }
    }

    pub(super) fn id(&self) -> String {
        self.id
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Take the id another process already wrote to `meta.json`.
    pub(super) fn adopt(&self, id: String) {
        *self.id.lock().unwrap_or_else(PoisonError::into_inner) = id;
    }

    pub(super) fn vectors_claimed(&self) -> bool {
        self.vectors_claimed.load(Ordering::Acquire)
    }

    pub(super) fn mark_vectors_claimed(&self) {
        self.vectors_claimed.store(true, Ordering::Release);
    }

    pub(super) fn graph_claimed(&self) -> bool {
        self.graph_claimed.load(Ordering::Acquire)
    }

    pub(super) fn mark_graph_claimed(&self) {
        self.graph_claimed.store(true, Ordering::Release);
    }
}

/// A new random workspace id: 128 bits, hex.
pub(super) fn new_id() -> Result<String> {
    let mut bytes = [0u8; 16];
    getrandom::getrandom(&mut bytes)
        .map_err(|error| Error::Message(format!("cannot draw a workspace id: {error}")))?;
    Ok(bytes.iter().map(|byte| format!("{byte:02x}")).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guarded<T>(body: impl FnOnce() -> T) -> T {
        // The takeover switch is process-wide; the tests run in parallel.
        static LOCK: Mutex<()> = Mutex::new(());
        let _guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        std::env::remove_var(TAKEOVER_ENV);
        let result = body();
        std::env::remove_var(TAKEOVER_ENV);
        result
    }

    #[test]
    fn the_recorded_owner_proceeds() {
        guarded(|| {
            assert_eq!(
                decide("c", Some("a"), "a", true, true).unwrap(),
                Claim::Owned
            );
        });
    }

    #[test]
    fn another_owner_is_refused_whatever_the_store_holds() {
        guarded(|| {
            for (fresh, holds) in [(true, true), (false, true), (true, false), (false, false)] {
                let error = decide("collection c", Some("a"), "b", fresh, holds).unwrap_err();
                let text = error.to_string();
                assert!(
                    text.contains("collection c belongs to workspace a"),
                    "{text}"
                );
                assert!(text.contains(TAKEOVER_ENV), "{text}");
            }
        });
    }

    #[test]
    fn a_new_workspace_is_refused_a_store_with_data_and_no_record() {
        guarded(|| {
            let error = decide("collection c", None, "b", true, true).unwrap_err();
            assert!(error.to_string().contains("no owner record"), "{error}");
        });
    }

    #[test]
    fn a_new_workspace_may_use_an_empty_store() {
        guarded(|| {
            assert_eq!(decide("c", None, "b", true, false).unwrap(), Claim::Stamp);
        });
    }

    #[test]
    fn a_workspace_that_named_the_store_adopts_a_legacy_one() {
        guarded(|| {
            assert_eq!(decide("c", None, "b", false, true).unwrap(), Claim::Stamp);
            assert_eq!(decide("c", None, "b", false, false).unwrap(), Claim::Stamp);
        });
    }

    #[test]
    fn the_takeover_switch_replaces_any_record() {
        guarded(|| {
            std::env::set_var(TAKEOVER_ENV, "1");
            assert_eq!(
                decide("c", Some("a"), "b", true, true).unwrap(),
                Claim::Stamp
            );
            assert_eq!(decide("c", None, "b", true, true).unwrap(), Claim::Stamp);
        });
    }

    #[test]
    fn ids_are_unique_hex() {
        let first = new_id().unwrap();
        let second = new_id().unwrap();
        assert_eq!(first.len(), 32);
        assert!(first.chars().all(|character| character.is_ascii_hexdigit()));
        assert_ne!(first, second);
    }

    #[test]
    fn adopting_replaces_the_id() {
        let ownership = Ownership::new("a".into(), true, true);
        assert_eq!(ownership.id(), "a");
        ownership.adopt("b".into());
        assert_eq!(ownership.id(), "b");
        assert!(!ownership.vectors_claimed());
        ownership.mark_vectors_claimed();
        assert!(ownership.vectors_claimed());
        assert!(!ownership.graph_claimed());
    }
}
