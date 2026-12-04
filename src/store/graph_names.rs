//! Entity names for the WebUI graph page: the label list, the best-connected
//! names and the name search.
//!
//! A workspace with its graph in memory answers from its rows. A query-only
//! (`--vector-ann`) workspace keeps the graph in the external store and asks
//! it; the PostgreSQL store answers from indexes, so the cost follows the
//! result, not the corpus.

use std::collections::{HashMap, HashSet};

use crate::edition::Date;
use crate::error::Result;
use crate::store::records::{StoredEntity, StoredRelation};
use crate::store::workspace::Workspace;

/// Words too common in GOST entity names to narrow a search.
const SEARCH_STOPWORDS: &[&str] = &[
    "сталь",
    "стали",
    "сталью",
    "сплав",
    "сплава",
    "сплавов",
    "марка",
    "марки",
    "марок",
    "гост",
    "стандарт",
    "стандарта",
];

/// Characters [`normalize`] folds after lowercasing, and their replacements:
/// `ё` and the Latin letters that look like Cyrillic ones. The PostgreSQL
/// store applies the same map with `translate`.
pub(super) const FOLD_FROM: &str = "ёabcehkmoptxy";
/// See [`FOLD_FROM`].
pub(super) const FOLD_TO: &str = "еавсенкмортху";

/// Lowercase and fold look-alike characters, so `Ст3` typed with a Latin `C`
/// finds the Cyrillic name.
pub(super) fn normalize(value: &str) -> String {
    value
        .to_lowercase()
        .chars()
        .map(|character| {
            FOLD_FROM
                .chars()
                .position(|from| from == character)
                .and_then(|index| FOLD_TO.chars().nth(index))
                .unwrap_or(character)
        })
        .collect()
}

/// Search words of a normalized query: alphanumeric runs (with `-`) of two
/// characters or more, without stopwords; the whole query when none is left.
pub(super) fn search_tokens(normalized: &str) -> Vec<String> {
    let tokens: Vec<String> = normalized
        .split(|character: char| !character.is_alphanumeric() && character != '-')
        .filter(|token| token.chars().count() >= 2 && !SEARCH_STOPWORDS.contains(token))
        .map(str::to_string)
        .collect();
    if tokens.is_empty() {
        vec![normalized.to_string()]
    } else {
        tokens
    }
}

/// Distinct entity names in force on `as_of`, in byte order.
pub(super) fn labels(entities: &[StoredEntity], as_of: Date) -> Vec<String> {
    let mut names: Vec<String> = entities
        .iter()
        .filter(|entity| entity.window.is_valid_on(as_of))
        .map(|entity| entity.name.clone())
        .collect();
    names.sort();
    names.dedup();
    names
}

/// Entity names in force on `as_of`, best connected first.
///
/// The degree is the number of distinct neighbours over the relations in
/// force; ties are broken by name.
pub(super) fn popular(
    entities: &[StoredEntity],
    relations: &[StoredRelation],
    as_of: Date,
    limit: usize,
) -> Vec<String> {
    let mut neighbours: HashMap<&str, HashSet<&str>> = HashMap::new();
    for relation in relations
        .iter()
        .filter(|relation| relation.window.is_valid_on(as_of))
    {
        neighbours
            .entry(relation.src.as_str())
            .or_default()
            .insert(relation.tgt.as_str());
        neighbours
            .entry(relation.tgt.as_str())
            .or_default()
            .insert(relation.src.as_str());
    }
    let degree = |name: &str| neighbours.get(name).map_or(0, HashSet::len);
    let mut names = labels(entities, as_of);
    names.sort_by(|left, right| {
        degree(right)
            .cmp(&degree(left))
            .then_with(|| left.cmp(right))
    });
    names.truncate(limit);
    names
}

/// Entity names in force on `as_of` that contain a word of `query`.
///
/// The exact name comes first, then names with every word, then names with
/// some; each group in byte order.
pub(super) fn search(
    entities: &[StoredEntity],
    as_of: Date,
    query: &str,
    limit: usize,
) -> Vec<String> {
    let query = normalize(query);
    let tokens = search_tokens(&query);
    let mut scored: Vec<(u8, &str)> = entities
        .iter()
        .filter(|entity| entity.window.is_valid_on(as_of))
        .filter_map(|entity| {
            let name = normalize(&entity.name);
            rank(&name, &query, &tokens).map(|rank| (rank, entity.name.as_str()))
        })
        .collect();
    scored.sort();
    scored.dedup_by(|left, right| left.1 == right.1);
    scored
        .into_iter()
        .map(|(_, name)| name.to_string())
        .take(limit)
        .collect()
}

fn rank(name: &str, query: &str, tokens: &[String]) -> Option<u8> {
    if !tokens.iter().any(|token| name.contains(token.as_str())) {
        None
    } else if name == query {
        Some(0)
    } else if tokens.iter().all(|token| name.contains(token.as_str())) {
        Some(1)
    } else {
        Some(2)
    }
}

impl Workspace {
    /// Distinct entity names in force on `as_of`, in byte order.
    ///
    /// # Errors
    ///
    /// Graph store failures.
    pub fn entity_labels(&self, as_of: Date) -> Result<Vec<String>> {
        match self.graph_on_demand() {
            Some(graph) => graph.labels(as_of),
            None => Ok(labels(&self.entities, as_of)),
        }
    }

    /// Entity names in force on `as_of`, best connected first.
    ///
    /// The external store ranks by the degree it keeps for every stored edge
    /// and lists only names with an edge.
    ///
    /// # Errors
    ///
    /// Graph store failures.
    pub fn popular_entity_labels(&self, limit: usize, as_of: Date) -> Result<Vec<String>> {
        match self.graph_on_demand() {
            Some(graph) => graph.top_names(limit, as_of),
            None => Ok(popular(&self.entities, &self.relations, as_of, limit)),
        }
    }

    /// Entity names in force on `as_of` matching `query`; see [`search`].
    ///
    /// # Errors
    ///
    /// Graph store failures.
    pub fn search_entity_labels(
        &self,
        query: &str,
        limit: usize,
        as_of: Date,
    ) -> Result<Vec<String>> {
        match self.graph_on_demand() {
            Some(graph) => graph.search_names(query, limit, as_of),
            None => Ok(search(&self.entities, as_of, query, limit)),
        }
    }

    /// True when an entity called `name` is in force on `as_of`.
    ///
    /// # Errors
    ///
    /// Graph store failures.
    pub fn has_entity(&self, name: &str, as_of: Date) -> Result<bool> {
        match self.graph_on_demand() {
            Some(graph) => Ok(!graph
                .load_names(&[name.to_string()], Some(as_of))?
                .is_empty()),
            None => Ok(self
                .entities
                .iter()
                .any(|entity| entity.name == name && entity.window.is_valid_on(as_of))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::records::Window;

    fn entity(name: &str) -> StoredEntity {
        StoredEntity {
            name: name.into(),
            ..StoredEntity::default()
        }
    }

    fn relation(src: &str, tgt: &str) -> StoredRelation {
        StoredRelation {
            src: src.into(),
            tgt: tgt.into(),
            ..StoredRelation::default()
        }
    }

    fn day() -> Date {
        Date::parse("2024-01-01").unwrap()
    }

    #[test]
    fn normalize_folds_latin_look_alikes_and_yo() {
        assert_eq!(normalize("Ст3 CТ3 ЁЛКА"), "ст3 ст3 елка");
        assert_eq!(FOLD_FROM.chars().count(), FOLD_TO.chars().count());
    }

    #[test]
    fn labels_are_distinct_and_in_force() {
        let mut ended = entity("old");
        ended.window = Window {
            valid_from: None,
            valid_to: Some(Date::parse("2020-01-01").unwrap()),
        };
        let entities = vec![entity("b"), entity("a"), entity("b"), ended];
        assert_eq!(labels(&entities, day()), ["a", "b"]);
    }

    #[test]
    fn popular_counts_distinct_neighbours() {
        let entities = vec![entity("hub"), entity("x"), entity("y"), entity("lone")];
        // Two rows of one pair count once.
        let relations = vec![
            relation("hub", "x"),
            relation("x", "hub"),
            relation("hub", "y"),
            relation("x", "y"),
            relation("y", "z"),
        ];
        assert_eq!(
            popular(&entities, &relations, day(), 10),
            ["y", "hub", "x", "lone"]
        );
        assert_eq!(popular(&entities, &relations, day(), 1), ["y"]);
    }

    #[test]
    fn search_ranks_exact_then_all_words_then_some() {
        let entities = vec![
            entity("Сталь 20 листовая"),
            entity("20 листовая"),
            entity("листовая"),
            entity("прокат 20"),
            entity("20 листовая"),
        ];
        assert_eq!(
            search(&entities, day(), "20 листовая", 10),
            ["20 листовая", "Сталь 20 листовая", "листовая", "прокат 20"]
        );
        assert_eq!(search(&entities, day(), "20 листовая", 1), ["20 листовая"]);
    }
}
