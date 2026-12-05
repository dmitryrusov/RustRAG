//! What the vector store holds of the workspace vectors.
//!
//! The workspace changes its vector list only by appending and by removing (a
//! new vector for a key removes the old record and appends the new one). The
//! list is therefore always the stored records that are left, in their stored
//! order, followed by the records added since. The ledger keeps the stored
//! `ord` and window of that leading part and the keys removed from it, so a
//! save sends the removed keys, the changed windows and the appended records
//! without reading the collection back.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use crate::store::records::{VectorKind, VectorRecord};

/// Stored `ord` and window of one point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StoredPoint {
    pub(super) ord: u64,
    /// `None` for a point written before the window existed.
    pub(super) window: Option<(u64, u64)>,
}

/// The stored part of the vector list.
#[derive(Debug)]
pub(super) struct LedgerState {
    /// One entry per leading vector, which the store holds unchanged.
    pub(super) stored: Vec<StoredPoint>,
    /// Keys of stored points removed from the list since.
    pub(super) removed: Vec<(VectorKind, String)>,
    /// Points in the collection after the last load or save.
    pub(super) count: u64,
}

/// The stored part of the vector list, or nothing when it is not known and the
/// next save compares the whole collection.
#[derive(Debug, Default)]
pub(crate) struct VectorLedger {
    state: Option<LedgerState>,
}

impl VectorLedger {
    /// A ledger for a list whose every vector is stored with `stored[i]`.
    ///
    /// The ordinals must increase, as a save writes them; otherwise the
    /// ledger stays unknown.
    pub(super) fn known(stored: Vec<StoredPoint>, count: u64) -> Self {
        if !stored.windows(2).all(|pair| pair[0].ord < pair[1].ord) {
            return Self::default();
        }
        Self {
            state: Some(LedgerState {
                stored,
                removed: Vec::new(),
                count,
            }),
        }
    }

    /// The ledger of a workspace, also after a panic in another holder.
    pub(super) fn of(lock: &mut Mutex<Self>) -> &mut Self {
        lock.get_mut().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn state(&self) -> Option<&LedgerState> {
        self.state.as_ref()
    }

    /// Stop tracking: the next save compares the whole collection.
    pub(super) fn forget(&mut self) {
        self.state = None;
    }

    /// `Vec::retain` that records the stored vectors it removes.
    pub(super) fn retain(
        &mut self,
        vectors: &mut Vec<VectorRecord>,
        mut keep: impl FnMut(&VectorRecord) -> bool,
    ) {
        let Some(state) = self.state.as_mut() else {
            vectors.retain(keep);
            return;
        };
        let prefix = state.stored.len();
        let mut dropped = vec![false; prefix];
        let mut index = 0;
        vectors.retain(|vector| {
            let kept = keep(vector);
            if !kept && index < prefix {
                dropped[index] = true;
                state.removed.push((vector.kind, vector.id.clone()));
            }
            index += 1;
            kept
        });
        if dropped.contains(&true) {
            let mut position = 0;
            state.stored.retain(|_| {
                position += 1;
                !dropped[position - 1]
            });
        }
    }

    /// Replace or insert `added` by `(kind, id)`: an existing vector with the
    /// same key is removed and the new one appended. Of two added vectors with
    /// one key the later wins.
    pub(super) fn put(&mut self, vectors: &mut Vec<VectorRecord>, added: Vec<VectorRecord>) {
        if added.is_empty() {
            return;
        }
        let mut last: HashMap<(VectorKind, &str), usize> = HashMap::with_capacity(added.len());
        for (index, vector) in added.iter().enumerate() {
            last.insert((vector.kind, vector.id.as_str()), index);
        }
        let keep: Vec<bool> = added
            .iter()
            .enumerate()
            .map(|(index, vector)| last[&(vector.kind, vector.id.as_str())] == index)
            .collect();
        self.retain(vectors, |existing| {
            !last.contains_key(&(existing.kind, existing.id.as_str()))
        });
        vectors.extend(
            added
                .into_iter()
                .zip(keep)
                .filter_map(|(vector, keep)| keep.then_some(vector)),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vector(id: &str, value: f32) -> VectorRecord {
        VectorRecord {
            kind: VectorKind::Chunk,
            id: id.into(),
            vector: vec![value],
        }
    }

    fn point(ord: u64) -> StoredPoint {
        StoredPoint { ord, window: None }
    }

    fn ids(vectors: &[VectorRecord]) -> Vec<&str> {
        vectors.iter().map(|vector| vector.id.as_str()).collect()
    }

    #[test]
    fn the_stored_part_stays_a_prefix() {
        let mut vectors = vec![vector("a", 0.0), vector("b", 0.0), vector("c", 0.0)];
        let mut ledger = VectorLedger::known(vec![point(0), point(1), point(2)], 3);
        ledger.put(&mut vectors, vec![vector("b", 1.0), vector("d", 0.0)]);
        assert_eq!(ids(&vectors), ["a", "c", "b", "d"]);
        let state = ledger.state().unwrap();
        assert_eq!(state.stored, [point(0), point(2)]);
        assert_eq!(state.removed, [(VectorKind::Chunk, "b".to_string())]);

        // Removing an appended vector does not touch the stored part.
        ledger.retain(&mut vectors, |vector| vector.id != "d");
        let state = ledger.state().unwrap();
        assert_eq!(state.stored.len(), 2);
        assert_eq!(state.removed.len(), 1);
        ledger.retain(&mut vectors, |vector| vector.id != "a");
        assert_eq!(ledger.state().unwrap().stored, [point(2)]);
        assert_eq!(ids(&vectors), ["c", "b"]);
    }

    #[test]
    fn the_later_of_two_added_vectors_wins() {
        let mut vectors = vec![vector("a", 0.0)];
        let mut ledger = VectorLedger::default();
        ledger.put(
            &mut vectors,
            vec![vector("a", 1.0), vector("b", 0.0), vector("a", 2.0)],
        );
        assert_eq!(ids(&vectors), ["b", "a"]);
        assert_eq!(vectors[1].vector, [2.0]);
    }

    #[test]
    fn ordinals_out_of_order_leave_the_ledger_unknown() {
        assert!(VectorLedger::known(vec![point(1), point(1)], 2)
            .state()
            .is_none());
        assert!(VectorLedger::known(vec![point(0), point(5)], 2)
            .state()
            .is_some());
    }
}
