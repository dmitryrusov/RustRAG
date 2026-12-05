//! Reconciliation keys shared by the graph stores.
//!
//! Every entity occurrence and relation gets a key derived from its content;
//! identical records in one save are told apart by an occurrence suffix. A
//! store compares the desired keys with the stored ones and writes only the
//! difference: a changed record has a new key (so it is deleted and recreated),
//! a record whose position moved only needs its `ord` updated. The ordinals
//! come from [`ordinals::assign`], so deleting a record moves no other one.

use std::borrow::Borrow;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;

use serde_json::json;

use crate::ids::md5_hex;
use crate::store::ordinals;
use crate::store::records::{StoredEntity, StoredRelation};

/// Key and position of every entity record.
pub(super) fn entity_keys(entities: &[StoredEntity]) -> Vec<(String, usize)> {
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut out = Vec::with_capacity(entities.len());
    for (ord, entity) in entities.iter().enumerate() {
        let base = entity_hash(entity);
        let count = seen.entry(base.clone()).or_insert(0);
        out.push((format!("{base}-{count}"), ord));
        *count += 1;
    }
    out
}

/// Key and position of every relation record.
pub(super) fn relation_keys(relations: &[StoredRelation]) -> Vec<(String, usize)> {
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut out = Vec::with_capacity(relations.len());
    for (ord, relation) in relations.iter().enumerate() {
        let base = relation_hash(relation);
        let count = seen.entry(base.clone()).or_insert(0);
        out.push((format!("{base}-{count}"), ord));
        *count += 1;
    }
    out
}

/// The minimal writes that turn the stored rows into the desired ones.
#[derive(Debug, Default)]
pub(super) struct GraphPlan {
    /// Keys that are no longer present.
    pub(super) deletes: Vec<String>,
    /// Positions in the desired list that must be created.
    pub(super) creates: Vec<usize>,
    /// Keys whose `ord` changed, with the new one.
    pub(super) moves: Vec<(String, u64)>,
    /// The `ord` of every desired record after the writes.
    pub(super) ords: Vec<u64>,
}

impl GraphPlan {
    /// True when the stored rows already match the desired ones.
    pub(super) fn is_empty(&self) -> bool {
        self.deletes.is_empty() && self.creates.is_empty() && self.moves.is_empty()
    }
}

/// Compare the stored `(key, ord)` rows with the desired keys.
pub(super) fn plan(current: &[(Option<String>, u64)], desired: &[(String, usize)]) -> GraphPlan {
    let current_by_key: HashMap<&str, u64> = current
        .iter()
        .filter_map(|(key, ord)| key.as_deref().map(|key| (key, *ord)))
        .collect();
    plan_against(&current_by_key, desired)
}

/// Compare stored keys and their `ord` with the desired keys.
///
/// `desired` lists every record in order. A stored key keeps its `ord` when
/// that still fits the order; see [`ordinals::assign`].
pub(super) fn plan_against<K: Borrow<str> + Eq + Hash>(
    stored: &HashMap<K, u64>,
    desired: &[(String, usize)],
) -> GraphPlan {
    let desired_keys: HashSet<&str> = desired.iter().map(|(key, _)| key.as_str()).collect();
    let deletes = stored
        .keys()
        .map(Borrow::borrow)
        .filter(|key| !desired_keys.contains(key))
        .map(str::to_string)
        .collect();
    let existing: Vec<Option<u64>> = desired
        .iter()
        .map(|(key, _)| stored.get(key.as_str()).copied())
        .collect();
    let ords = ordinals::assign(&existing);
    let mut plan = GraphPlan {
        deletes,
        ..GraphPlan::default()
    };
    for (index, ((key, _), ord)) in desired.iter().zip(&ords).enumerate() {
        match existing[index] {
            Some(current) if current == *ord => {}
            Some(_) => plan.moves.push((key.clone(), *ord)),
            None => plan.creates.push(index),
        }
    }
    plan.ords = ords;
    plan
}

/// Every canonical name the graph needs: entity names and relation endpoints.
pub(super) fn collect_names(
    entities: &[StoredEntity],
    relations: &[StoredRelation],
) -> Vec<String> {
    let mut names = std::collections::BTreeSet::new();
    for entity in entities {
        names.insert(entity.name.clone());
    }
    for relation in relations {
        names.insert(relation.src.clone());
        names.insert(relation.tgt.clone());
    }
    names.into_iter().collect()
}

/// Content hash of an entity occurrence.
///
/// The window is part of the hash, so a record whose validity changed is
/// rewritten; the occurrence suffix added by [`entity_keys`] keeps two
/// identical records apart.
fn entity_hash(entity: &StoredEntity) -> String {
    let canonical = json!({
        "name": entity.name,
        "document_id": entity.document_id,
        "entity_type": entity.entity_type,
        "description": entity.description,
        "source_ids": entity.source_ids,
        "file_path": entity.file_path,
        "valid_from": entity.window.valid_from.map(|date| date.to_string()),
        "valid_to": entity.window.valid_to.map(|date| date.to_string()),
    });
    md5_hex(canonical.to_string().as_bytes())
}

fn relation_hash(relation: &StoredRelation) -> String {
    let canonical = json!({
        "src": relation.src,
        "tgt": relation.tgt,
        "document_id": relation.document_id,
        "description": relation.description,
        "keywords": relation.keywords,
        "weight": relation.weight,
        "source_ids": relation.source_ids,
        "file_path": relation.file_path,
        "valid_from": relation.window.valid_from.map(|date| date.to_string()),
        "valid_to": relation.window.valid_to.map(|date| date.to_string()),
    });
    md5_hex(canonical.to_string().as_bytes())
}
