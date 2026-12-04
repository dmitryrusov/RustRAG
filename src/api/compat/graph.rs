//! `/graphs` and `/graph/*` for the compatible WebUI API.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use axum::extract::{Query, State};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use super::{today, workspace};
use crate::api::cache::WorkspaceHandle;
use crate::api::{ApiError, AppState};
use crate::pipeline::LocalEmbedder;
use crate::store::records::{StoredEntity, StoredRelation, VectorKind, VectorRecord};
use crate::store::{
    EntityCreate, EntityEdit, GraphReport, RelationCreate, RelationEdit, Workspace,
};

#[derive(Debug, Default, Deserialize)]
pub(super) struct GraphRequest {
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    max_depth: Option<usize>,
    #[serde(default)]
    max_nodes: Option<usize>,
}

pub(super) async fn graphs(
    State(state): State<AppState>,
    Query(request): Query<GraphRequest>,
) -> Result<Json<Value>, ApiError> {
    let workspace = workspace(&state).await?;
    let workspace = workspace.read().await;
    let label = request.label.as_deref().unwrap_or("*");
    let depth = request.max_depth.unwrap_or(3).clamp(1, 10);
    let nodes = request.max_nodes.unwrap_or(1000).clamp(1, 5000);
    // The slice is bounded by `nodes`, so a PostgreSQL workspace answers from
    // keys instead of materializing the whole graph.
    let (entities, relations) = workspace
        .graph_slice(Some(label), depth, nodes)
        .map_err(ApiError::from)?;
    let view = graph_view(&entities, &relations, label, depth, nodes);
    Ok(Json(view))
}

fn graph_view(
    entities: &[StoredEntity],
    relations: &[StoredRelation],
    label: &str,
    max_depth: usize,
    max_nodes: usize,
) -> Value {
    let as_of = today();
    let entities: Vec<_> = entities
        .iter()
        .filter(|entity| entity.window.is_valid_on(as_of))
        .collect();
    let relations: Vec<_> = relations
        .iter()
        .filter(|relation| relation.window.is_valid_on(as_of))
        .collect();
    let mut adjacency: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut degree: HashMap<&str, usize> = HashMap::new();
    for relation in &relations {
        adjacency
            .entry(relation.src.as_str())
            .or_default()
            .push(relation.tgt.as_str());
        adjacency
            .entry(relation.tgt.as_str())
            .or_default()
            .push(relation.src.as_str());
        *degree.entry(relation.src.as_str()).or_insert(0) += 1;
        if relation.src != relation.tgt {
            *degree.entry(relation.tgt.as_str()).or_insert(0) += 1;
        }
    }

    let mut selected: Vec<&str> = if label == "*" {
        let mut names: Vec<&str> = entities.iter().map(|entity| entity.name.as_str()).collect();
        names.sort_by(|left, right| {
            degree
                .get(*right)
                .copied()
                .unwrap_or(0)
                .cmp(&degree.get(*left).copied().unwrap_or(0))
                .then_with(|| left.cmp(right))
        });
        names
    } else if entities.iter().any(|entity| entity.name == label) {
        let mut seen: HashSet<&str> = HashSet::new();
        let mut order = Vec::new();
        let mut frontier = vec![label];
        for depth in 0..=max_depth {
            let mut next = Vec::new();
            for node in frontier {
                if !seen.insert(node) {
                    continue;
                }
                order.push(node);
                if depth < max_depth {
                    if let Some(neighbours) = adjacency.get(node) {
                        next.extend(neighbours.iter().copied());
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            frontier = next;
        }
        order
    } else {
        Vec::new()
    };
    let total = selected.len();
    selected.truncate(max_nodes);
    let selected_set: HashSet<&str> = selected.iter().copied().collect();

    let mut nodes = Vec::new();
    for entity in &entities {
        if !selected_set.contains(entity.name.as_str()) {
            continue;
        }
        nodes.push(json!({
            "id": entity.name,
            "labels": [entity.name],
            "properties": {
                "entity_id": entity.name,
                "entity_type": entity.entity_type,
                "description": entity.description,
                "source_id": entity.source_ids.join("<SEP>"),
                "file_path": entity.file_path
            }
        }));
    }
    let mut edges = Vec::new();
    let mut seen_edges = HashSet::new();
    for relation in &relations {
        if !selected_set.contains(relation.src.as_str())
            || !selected_set.contains(relation.tgt.as_str())
        {
            continue;
        }
        let (source, target) = if relation.src <= relation.tgt {
            (relation.src.as_str(), relation.tgt.as_str())
        } else {
            (relation.tgt.as_str(), relation.src.as_str())
        };
        let id = format!("{source}-{target}");
        if !seen_edges.insert(id.clone()) {
            continue;
        }
        edges.push(json!({
            "id": id,
            "type": "DIRECTED",
            "source": source,
            "target": target,
            "properties": {
                "description": relation.description,
                "keywords": relation.keywords,
                "weight": relation.weight,
                "source_id": relation.source_ids.join("<SEP>"),
                "file_path": relation.file_path
            }
        }));
    }
    json!({
        "nodes": nodes,
        "edges": edges,
        "is_truncated": total > max_nodes
    })
}

pub(super) async fn labels(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let workspace = workspace(&state).await?;
    let workspace = workspace.read().await;
    let mut names: Vec<&str> = workspace
        .entities()
        .iter()
        .filter(|entity| entity.window.is_valid_on(today()))
        .map(|entity| entity.name.as_str())
        .collect();
    names.sort();
    Ok(Json(json!(names)))
}

pub(super) async fn popular_labels(
    State(state): State<AppState>,
    Query(request): Query<HashMap<String, String>>,
) -> Result<Json<Value>, ApiError> {
    let limit = request
        .get("limit")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(300)
        .clamp(1, 1000);
    let workspace = workspace(&state).await?;
    let workspace = workspace.read().await;
    let degree = degree_map(&workspace);
    let mut names: Vec<String> = workspace
        .entities()
        .iter()
        .filter(|entity| entity.window.is_valid_on(today()))
        .map(|entity| entity.name.clone())
        .collect();
    names.sort_by(|left, right| {
        degree
            .get(right)
            .copied()
            .unwrap_or(0)
            .cmp(&degree.get(left).copied().unwrap_or(0))
            .then_with(|| left.cmp(right))
    });
    names.truncate(limit);
    Ok(Json(json!(names)))
}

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

fn normalize_search(value: &str) -> String {
    value
        .to_lowercase()
        .replace('ё', "е")
        .chars()
        .map(|character| match character {
            'a' => 'а',
            'b' => 'в',
            'c' => 'с',
            'e' => 'е',
            'h' => 'н',
            'k' => 'к',
            'm' => 'м',
            'o' => 'о',
            'p' => 'р',
            't' => 'т',
            'x' => 'х',
            'y' => 'у',
            other => other,
        })
        .collect()
}

fn search_tokens(query: &str) -> Vec<String> {
    let normalized = normalize_search(query);
    let tokens: Vec<String> = normalized
        .split(|character: char| !character.is_alphanumeric() && character != '-')
        .filter(|token| token.len() >= 2 && !SEARCH_STOPWORDS.contains(token))
        .map(str::to_string)
        .collect();
    if tokens.is_empty() {
        vec![normalized]
    } else {
        tokens
    }
}

pub(super) async fn search_labels(
    State(state): State<AppState>,
    Query(request): Query<HashMap<String, String>>,
) -> Result<Json<Value>, ApiError> {
    let query = normalize_search(&request.get("q").cloned().unwrap_or_default());
    let tokens = search_tokens(&query);
    let limit = request
        .get("limit")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(50)
        .clamp(1, 100);
    let workspace = workspace(&state).await?;
    let workspace = workspace.read().await;
    let mut scored: Vec<(u8, String)> = workspace
        .entities()
        .iter()
        .filter(|entity| entity.window.is_valid_on(today()))
        .filter_map(|entity| {
            let name = normalize_search(&entity.name);
            let matched = tokens
                .iter()
                .filter(|token| name.contains(token.as_str()))
                .count();
            if matched == 0 {
                return None;
            }
            let rank = if name == query {
                0
            } else if tokens.iter().all(|token| name.contains(token.as_str())) {
                1
            } else {
                2
            };
            Some((rank, entity.name.clone()))
        })
        .collect();
    scored.sort_by(|left, right| left.0.cmp(&right.0).then(left.1.cmp(&right.1)));
    scored.dedup_by(|left, right| left.1 == right.1);
    let names: Vec<String> = scored
        .into_iter()
        .map(|(_, name)| name)
        .take(limit)
        .collect();
    Ok(Json(json!(names)))
}

pub(super) async fn entity_exists(
    State(state): State<AppState>,
    Query(request): Query<HashMap<String, String>>,
) -> Result<Json<Value>, ApiError> {
    let name = request.get("name").cloned().unwrap_or_default();
    let workspace = workspace(&state).await?;
    let workspace = workspace.read().await;
    let exists = workspace
        .entities()
        .iter()
        .any(|entity| entity.name == name && entity.window.is_valid_on(today()));
    Ok(Json(json!({"exists": exists})))
}

fn degree_map(workspace: &Workspace) -> HashMap<String, usize> {
    let mut degree = HashMap::new();
    for relation in workspace
        .relations()
        .iter()
        .filter(|relation| relation.window.is_valid_on(today()))
    {
        *degree.entry(relation.src.clone()).or_insert(0) += 1;
        if relation.src != relation.tgt {
            *degree.entry(relation.tgt.clone()).or_insert(0) += 1;
        }
    }
    degree
}

#[derive(Debug, Deserialize)]
pub(super) struct EntityEditRequest {
    entity_name: String,
    #[serde(default)]
    updated_data: HashMap<String, Value>,
    #[serde(default)]
    allow_rename: bool,
    #[serde(default)]
    allow_merge: bool,
}

pub(super) async fn edit_entity(
    State(state): State<AppState>,
    Json(request): Json<EntityEditRequest>,
) -> Result<Json<Value>, ApiError> {
    let name = request.entity_name.trim().to_string();
    if name.is_empty() {
        return Err(ApiError::bad_request("entity_name must not be empty"));
    }
    let edit = EntityEdit {
        name: name.clone(),
        rename_to: request
            .allow_rename
            .then(|| {
                request
                    .updated_data
                    .get("entity_name")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .flatten(),
        entity_type: request
            .updated_data
            .get("entity_type")
            .and_then(Value::as_str)
            .map(str::to_string),
        description: request
            .updated_data
            .get("description")
            .and_then(Value::as_str)
            .map(str::to_string),
        allow_merge: request.allow_merge,
    };
    for key in request.updated_data.keys() {
        if !matches!(
            key.as_str(),
            "entity_name" | "entity_type" | "description" | "source_id" | "file_path"
        ) {
            return Err(ApiError::bad_request(format!(
                "unsupported entity field: {key}"
            )));
        }
    }

    let handle = workspace(&state).await?;
    let provider = {
        let workspace = handle.read().await;
        provider_editor(&state, &workspace)?
    };
    let mut workspace = handle.write().await;
    let embedder = if provider.is_some() {
        None
    } else {
        workspace.embedding_dimensions().map(LocalEmbedder::new)
    };
    let edited = workspace
        .edit_entity(&edit, Some(&state.analyzer), embedder.as_ref())
        .map_err(map_edit_error)?;
    let pending = if provider.is_some() {
        entity_pending_vectors(&workspace, &edited.name)
    } else {
        Vec::new()
    };
    if provider.is_none() {
        workspace.save()?;
    }
    drop(workspace);
    if provider.is_some() {
        install_provider_vectors(&state, &handle, pending).await?;
    }
    let renamed = edited.name != name;
    Ok(Json(json!({
        "status": "success",
        "message": if renamed { format!("Entity renamed to '{}'", edited.name) } else { "Entity updated successfully".to_string() },
        "data": {
            "entity_name": edited.name,
            "entity_type": edited.entity_type,
            "description": edited.description,
            "source_id": edited.source_ids.join("<SEP>"),
            "file_path": edited.file_path
        },
        "operation_summary": {
            "merged": renamed && request.allow_merge,
            "merge_status": if renamed && request.allow_merge { "success" } else { "not_attempted" },
            "merge_error": Value::Null,
            "operation_status": "success",
            "target_entity": if renamed { Value::String(edited.name.clone()) } else { Value::Null },
            "final_entity": edited.name,
            "renamed": renamed
        }
    })))
}

#[derive(Debug, Deserialize)]
pub(super) struct RelationEditRequest {
    source_id: String,
    target_id: String,
    #[serde(default)]
    updated_data: HashMap<String, Value>,
}

pub(super) async fn edit_relation(
    State(state): State<AppState>,
    Json(request): Json<RelationEditRequest>,
) -> Result<Json<Value>, ApiError> {
    if request.source_id.trim().is_empty() || request.target_id.trim().is_empty() {
        return Err(ApiError::bad_request(
            "relation endpoints must not be empty",
        ));
    }
    for key in request.updated_data.keys() {
        if !matches!(
            key.as_str(),
            "description" | "keywords" | "weight" | "source_id" | "file_path"
        ) {
            return Err(ApiError::bad_request(format!(
                "unsupported relation field: {key}"
            )));
        }
    }
    let weight = match request.updated_data.get("weight") {
        Some(value) => Some(
            value
                .as_f64()
                .ok_or_else(|| ApiError::bad_request("relation weight must be a number"))?,
        ),
        None => None,
    };
    let edit = RelationEdit {
        src: request.source_id,
        tgt: request.target_id,
        description: request
            .updated_data
            .get("description")
            .and_then(Value::as_str)
            .map(str::to_string),
        keywords: request
            .updated_data
            .get("keywords")
            .and_then(Value::as_str)
            .map(str::to_string),
        weight,
    };
    let handle = workspace(&state).await?;
    let provider = {
        let workspace = handle.read().await;
        provider_editor(&state, &workspace)?
    };
    let mut workspace = handle.write().await;
    let embedder = if provider.is_some() {
        None
    } else {
        workspace.embedding_dimensions().map(LocalEmbedder::new)
    };
    let edited = workspace
        .edit_relation(&edit, Some(&state.analyzer), embedder.as_ref())
        .map_err(map_edit_error)?;
    let pending = if provider.is_some() {
        relation_vector_request(&workspace, &edited.src, &edited.tgt)
            .into_iter()
            .collect()
    } else {
        Vec::new()
    };
    if provider.is_none() {
        workspace.save()?;
    }
    drop(workspace);
    if provider.is_some() {
        install_provider_vectors(&state, &handle, pending).await?;
    }
    Ok(Json(json!({
        "status": "success",
        "message": "Relation updated successfully",
        "data": {
            "source": edited.src,
            "target": edited.tgt,
            "description": edited.description,
            "keywords": edited.keywords,
            "weight": edited.weight,
            "source_id": edited.source_ids.join("<SEP>"),
            "file_path": edited.file_path
        }
    })))
}

fn map_edit_error(error: crate::Error) -> ApiError {
    let message = error.to_string();
    if message.contains("not found") {
        ApiError::not_found(message)
    } else if message.contains("already exists") || message.contains("below evidence") {
        ApiError::conflict(message)
    } else {
        ApiError::bad_request(message)
    }
}

/// Provider client usable for this workspace, or `None` for local vectors.
///
/// A provider workspace may only be edited by a server configured with the
/// same binding; a local workspace may not receive provider vectors.
fn provider_editor(
    state: &AppState,
    workspace: &Workspace,
) -> Result<Option<Arc<crate::embed::EmbeddingClient>>, ApiError> {
    let binding = workspace
        .pipeline_config()
        .and_then(|config| config.embedding_binding);
    match (&state.embedder, binding) {
        (Some(embedder), Some(existing)) => {
            let current = format!(
                "{}:{}",
                embedder.config().kind.as_str(),
                embedder.config().model
            );
            if existing != current {
                return Err(ApiError::bad_request(format!(
                    "workspace vectors were produced by {existing}, not {current}; \
                     re-index it or point the provider at the same model"
                )));
            }
            Ok(Some(embedder.clone()))
        }
        (Some(_), None) => Err(ApiError::bad_request(
            "workspace uses local vectors; a provider graph edit would mix vector spaces",
        )),
        (None, Some(_)) => Err(ApiError::bad_request(
            "workspace uses provider embeddings; configure the server embedding provider \
             to edit its graph",
        )),
        (None, None) => Ok(None),
    }
}

/// A vector request collected after the edit, before the provider call.
struct PendingVector {
    kind: VectorKind,
    id: String,
    text: String,
}

fn entity_vector_request(workspace: &Workspace, name: &str) -> Option<PendingVector> {
    let records: Vec<_> = workspace
        .entities()
        .iter()
        .filter(|entity| entity.name == name)
        .collect();
    if records.is_empty() {
        return None;
    }
    let entity_type = records
        .iter()
        .find(|entity| !entity.entity_type.trim().is_empty())
        .map(|entity| entity.entity_type.trim())
        .unwrap_or("UNKNOWN");
    let descriptions: Vec<&str> = records
        .iter()
        .map(|entity| entity.description.trim())
        .filter(|description| !description.is_empty())
        .take(3)
        .collect();
    Some(PendingVector {
        kind: VectorKind::Entity,
        id: name.to_string(),
        text: format!("{name}\n{entity_type}\n{}", descriptions.join("\n")),
    })
}

fn relation_vector_request(workspace: &Workspace, src: &str, tgt: &str) -> Option<PendingVector> {
    let key = crate::retrieval::pair_key(src, tgt);
    let relation = workspace
        .relations()
        .iter()
        .find(|relation| crate::retrieval::pair_key(&relation.src, &relation.tgt) == key)?;
    Some(PendingVector {
        kind: VectorKind::Relation,
        id: format!("{}→{}", key.0, key.1),
        text: format!(
            "{} {}\n{}\n{}",
            relation.src, relation.tgt, relation.keywords, relation.description
        ),
    })
}

/// Collect the entity and every unique relation touching it.
fn entity_pending_vectors(workspace: &Workspace, name: &str) -> Vec<PendingVector> {
    let mut pending = Vec::new();
    if let Some(entity) = entity_vector_request(workspace, name) {
        pending.push(entity);
    }
    let mut seen = HashSet::new();
    for relation in workspace.relations() {
        if relation.src != name && relation.tgt != name {
            continue;
        }
        let key = crate::retrieval::pair_key(&relation.src, &relation.tgt);
        if !seen.insert(key.clone()) {
            continue;
        }
        if let Some(request) = relation_vector_request(workspace, &key.0, &key.1) {
            pending.push(request);
        }
    }
    pending
}

/// Embed the collected texts and install them in one batch.
///
/// The network call happens outside the workspace write lock; the edit is
/// already in memory at this point, so a reader between the two locks can see
/// the new text with the old vector for one request. `serve` assumes one
/// writer, and the next save makes the pair consistent.
async fn install_provider_vectors(
    state: &AppState,
    handle: &Arc<WorkspaceHandle>,
    pending: Vec<PendingVector>,
) -> Result<(), ApiError> {
    if pending.is_empty() {
        return Ok(());
    }
    let embedder = state
        .embedder
        .as_ref()
        .ok_or_else(|| ApiError::bad_request("the server has no embedding provider"))?;
    let texts: Vec<String> = pending.iter().map(|item| item.text.clone()).collect();
    let vectors = embedder.embed(&texts).await.map_err(ApiError::from)?;
    if vectors.len() != pending.len() {
        return Err(ApiError::internal(format!(
            "embedding provider returned {} vectors for {} graph records",
            vectors.len(),
            pending.len()
        )));
    }
    let dimensions = { handle.read().await.embedding_dimensions() };
    for vector in &vectors {
        if let Some(expected) = dimensions {
            if vector.len() != expected {
                return Err(ApiError::bad_request(format!(
                    "workspace vectors have dimension {expected}, provider returned {}",
                    vector.len()
                )));
            }
        }
    }
    let records: Vec<VectorRecord> = pending
        .into_iter()
        .zip(vectors)
        .map(|(item, vector)| VectorRecord {
            kind: item.kind,
            id: item.id,
            vector,
        })
        .collect();
    let mut workspace = handle.write().await;
    workspace.put_vectors(records);
    workspace.save()?;
    Ok(())
}

/// Split the source's `<SEP>`-joined evidence ids.
fn source_ids(value: Option<&Value>) -> Vec<String> {
    match value {
        Some(Value::String(text)) => text
            .split("<SEP>")
            .map(|id| id.trim().to_string())
            .filter(|id| !id.is_empty())
            .collect(),
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .map(|id| id.trim().to_string())
            .filter(|id| !id.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

fn string_field(data: &HashMap<String, Value>, key: &str) -> Option<String> {
    data.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

#[derive(Debug, Deserialize)]
pub(super) struct EntityCreateRequest {
    entity_name: String,
    #[serde(default)]
    entity_data: HashMap<String, Value>,
}

pub(super) async fn create_entity(
    State(state): State<AppState>,
    Json(request): Json<EntityCreateRequest>,
) -> Result<Json<Value>, ApiError> {
    let name = request.entity_name.trim().to_string();
    if name.is_empty() {
        return Err(ApiError::bad_request("entity_name must not be empty"));
    }
    for key in request.entity_data.keys() {
        if !matches!(
            key.as_str(),
            "description" | "entity_type" | "source_id" | "file_path" | "created_at"
        ) {
            return Err(ApiError::bad_request(format!(
                "unsupported entity field: {key}"
            )));
        }
    }
    let create = EntityCreate {
        name: name.clone(),
        entity_type: string_field(&request.entity_data, "entity_type").unwrap_or_default(),
        description: string_field(&request.entity_data, "description").unwrap_or_default(),
        source_ids: source_ids(request.entity_data.get("source_id")),
        file_path: string_field(&request.entity_data, "file_path").unwrap_or_default(),
    };
    let handle = workspace(&state).await?;
    let provider = {
        let workspace = handle.read().await;
        provider_editor(&state, &workspace)?
    };
    let mut workspace = handle.write().await;
    let embedder = if provider.is_some() {
        None
    } else {
        workspace.embedding_dimensions().map(LocalEmbedder::new)
    };
    let created = workspace
        .create_entity(&create, Some(&state.analyzer), embedder.as_ref())
        .map_err(map_edit_error)?;
    let pending = if provider.is_some() {
        entity_vector_request(&workspace, &created.name)
            .into_iter()
            .collect()
    } else {
        Vec::new()
    };
    if provider.is_none() {
        workspace.save()?;
    }
    drop(workspace);
    if provider.is_some() {
        install_provider_vectors(&state, &handle, pending).await?;
    }
    Ok(Json(json!({
        "status": "success",
        "message": format!("Entity '{}' created successfully", created.name),
        "data": {
            "entity_name": created.name,
            "entity_type": created.entity_type,
            "description": created.description,
            "source_id": created.source_ids.join("<SEP>"),
            "file_path": created.file_path
        }
    })))
}

#[derive(Debug, Deserialize)]
pub(super) struct RelationCreateRequest {
    source_entity: String,
    target_entity: String,
    #[serde(default)]
    relation_data: HashMap<String, Value>,
}

pub(super) async fn create_relation(
    State(state): State<AppState>,
    Json(request): Json<RelationCreateRequest>,
) -> Result<Json<Value>, ApiError> {
    for key in request.relation_data.keys() {
        if !matches!(
            key.as_str(),
            "description" | "keywords" | "weight" | "source_id" | "file_path" | "created_at"
        ) {
            return Err(ApiError::bad_request(format!(
                "unsupported relation field: {key}"
            )));
        }
    }
    let weight = match request.relation_data.get("weight") {
        Some(Value::Null) | None => None,
        Some(value) => Some(
            value
                .as_f64()
                .ok_or_else(|| ApiError::bad_request("relation weight must be a number"))?,
        ),
    };
    let create = RelationCreate {
        src: request.source_entity.trim().to_string(),
        tgt: request.target_entity.trim().to_string(),
        description: string_field(&request.relation_data, "description").unwrap_or_default(),
        keywords: string_field(&request.relation_data, "keywords").unwrap_or_default(),
        source_ids: source_ids(request.relation_data.get("source_id")),
        file_path: string_field(&request.relation_data, "file_path").unwrap_or_default(),
        weight,
    };
    let handle = workspace(&state).await?;
    let provider = {
        let workspace = handle.read().await;
        provider_editor(&state, &workspace)?
    };
    let mut workspace = handle.write().await;
    let embedder = if provider.is_some() {
        None
    } else {
        workspace.embedding_dimensions().map(LocalEmbedder::new)
    };
    let created = workspace
        .create_relation(&create, Some(&state.analyzer), embedder.as_ref())
        .map_err(map_edit_error)?;
    let pending = if provider.is_some() {
        relation_vector_request(&workspace, &created.src, &created.tgt)
            .into_iter()
            .collect()
    } else {
        Vec::new()
    };
    if provider.is_none() {
        workspace.save()?;
    }
    drop(workspace);
    if provider.is_some() {
        install_provider_vectors(&state, &handle, pending).await?;
    }
    Ok(Json(json!({
        "status": "success",
        "message": format!(
            "Relation created successfully between '{}' and '{}'",
            created.src, created.tgt
        ),
        "data": {
            "src_id": created.src,
            "tgt_id": created.tgt,
            "description": created.description,
            "keywords": created.keywords,
            "weight": created.weight,
            "source_id": created.source_ids.join("<SEP>"),
            "file_path": created.file_path
        }
    })))
}

#[derive(Debug, Deserialize)]
pub(super) struct EntityMergeRequest {
    entities_to_change: Vec<String>,
    entity_to_change_into: String,
}

pub(super) async fn merge_entities(
    State(state): State<AppState>,
    Json(request): Json<EntityMergeRequest>,
) -> Result<Json<Value>, ApiError> {
    let handle = workspace(&state).await?;
    let provider = {
        let workspace = handle.read().await;
        provider_editor(&state, &workspace)?
    };
    let mut workspace = handle.write().await;
    let embedder = if provider.is_some() {
        None
    } else {
        workspace.embedding_dimensions().map(LocalEmbedder::new)
    };
    let report = workspace
        .merge_entities(
            &request.entities_to_change,
            &request.entity_to_change_into,
            Some(&state.analyzer),
            embedder.as_ref(),
        )
        .map_err(map_edit_error)?;
    let pending = if provider.is_some() {
        entity_pending_vectors(&workspace, &report.entity_name)
    } else {
        Vec::new()
    };
    if provider.is_none() {
        workspace.save()?;
    }
    drop(workspace);
    if provider.is_some() {
        install_provider_vectors(&state, &handle, pending).await?;
    }
    Ok(Json(json!({
        "status": "success",
        "message": format!(
            "Successfully merged {} entities into '{}'",
            report.deleted_entities.len(),
            report.entity_name
        ),
        "data": {
            "merged_entity": report.entity_name,
            "entity_name": report.entity_name,
            "deleted_entities": report.deleted_entities,
            "relationships_transferred": report.relationships_transferred
        }
    })))
}

#[derive(Debug, Deserialize)]
pub(super) struct DeleteEntityRequest {
    entity_name: String,
}

pub(super) async fn delete_entity(
    State(state): State<AppState>,
    Json(request): Json<DeleteEntityRequest>,
) -> Result<Json<Value>, ApiError> {
    let name = request.entity_name.trim().to_string();
    if name.is_empty() {
        return Err(ApiError::bad_request("entity_name must not be empty"));
    }
    let workspace = workspace(&state).await?;
    let mut workspace = workspace.write().await;
    let report = workspace.delete_entity(&name).map_err(map_edit_error)?;
    workspace.save()?;
    Ok(Json(deletion_result(
        &format!("Entity '{name}' deleted successfully"),
        &report,
    )))
}

#[derive(Debug, Deserialize)]
pub(super) struct DeleteRelationRequest {
    source_entity: String,
    target_entity: String,
}

pub(super) async fn delete_relation(
    State(state): State<AppState>,
    Json(request): Json<DeleteRelationRequest>,
) -> Result<Json<Value>, ApiError> {
    let workspace = workspace(&state).await?;
    let mut workspace = workspace.write().await;
    let report = workspace
        .delete_relation(request.source_entity.trim(), request.target_entity.trim())
        .map_err(map_edit_error)?;
    workspace.save()?;
    Ok(Json(deletion_result(
        &format!(
            "Relation between '{}' and '{}' deleted successfully",
            request.source_entity, request.target_entity
        ),
        &report,
    )))
}

fn deletion_result(message: &str, report: &GraphReport) -> Value {
    json!({
        "status": "success",
        "doc_id": "",
        "message": message,
        "status_code": 200,
        "file_path": Value::Null,
        "entities_removed": report.entities,
        "relations_removed": report.relations
    })
}
