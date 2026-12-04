//! SQL and the writer thread for the PostgreSQL graph store.

use std::sync::mpsc::Receiver;

use sqlx::postgres::{PgPool, PgPoolOptions};
use sqlx::{Postgres, Row, Transaction};

use crate::edition::Date;
use crate::error::{Error, Result};
use crate::store::graph_keys;
use crate::store::records::{StoredEntity, StoredRelation, Window};

use super::{Command, RankedIncident};

/// Rows per statement. A document contributes thousands of records; keeping a
/// statement to a few thousand rows bounds the parameter count and the memory.
const BATCH: usize = 2_000;

/// Edges one `load_incident` call may return, shared by its names.
const INCIDENT_BUDGET: usize = 10_000;

/// Edges per name even when [`INCIDENT_BUDGET`] is spread over many names.
const INCIDENT_MIN_PER_NAME: usize = 16;

/// Occurrences `load_names` returns per entity name.
const MAX_OCCURRENCES_PER_NAME: usize = 1_000;

const SCHEMA: &[&str] = &[
    "create table if not exists rustrag_graph_entity (
        workspace text not null,
        name text not null,
        primary key (workspace, name)
    )",
    "create table if not exists rustrag_graph_occurrence (
        workspace text not null,
        key text not null,
        ord bigint not null,
        name text not null,
        document_id text,
        entity_type text not null default '',
        description text not null default '',
        source_ids text not null default '[]',
        file_path text not null default '',
        valid_from text,
        valid_to text,
        primary key (workspace, key)
    )",
    "create index if not exists rustrag_graph_occurrence_name
        on rustrag_graph_occurrence (workspace, name)",
    "create index if not exists rustrag_graph_occurrence_ord
        on rustrag_graph_occurrence (workspace, ord)",
    "create table if not exists rustrag_graph_relation (
        workspace text not null,
        key text not null,
        ord bigint not null,
        src text not null,
        tgt text not null,
        document_id text,
        description text not null default '',
        keywords text not null default '',
        weight double precision not null default 1,
        source_ids text not null default '[]',
        file_path text not null default '',
        valid_from text,
        valid_to text,
        primary key (workspace, key)
    )",
    // The endpoint indexes cover the columns of the incident and degree reads,
    // so a hub's thousands of edges are counted without heap fetches, and
    // find a pair without scanning every edge of its source. They replace the
    // plain `(workspace, src)` / `(workspace, tgt)` indexes.
    "create index if not exists rustrag_graph_relation_src_tgt
        on rustrag_graph_relation (workspace, src, tgt)
        include (weight, ord, valid_from, valid_to)",
    "create index if not exists rustrag_graph_relation_tgt_src
        on rustrag_graph_relation (workspace, tgt, src)
        include (weight, ord, valid_from, valid_to)",
    "drop index if exists rustrag_graph_relation_src",
    "drop index if exists rustrag_graph_relation_tgt",
    "create index if not exists rustrag_graph_relation_ord
        on rustrag_graph_relation (workspace, ord)",
];

pub(super) fn worker(url: String, workspace: String, rx: Receiver<Command>) {
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            let message = format!("cannot start the PostgreSQL graph runtime: {error}");
            while let Ok(command) = rx.recv() {
                reject(command, &message);
            }
            return;
        }
    };
    let pool = match runtime.block_on(connect(&url)) {
        Ok(pool) => pool,
        Err(error) => {
            let message = redact_secret(&error.to_string(), &url);
            while let Ok(command) = rx.recv() {
                reject(command, &message);
            }
            return;
        }
    };
    if let Err(error) = runtime.block_on(ensure_schema(&pool)) {
        let message = redact_secret(&error.to_string(), &url);
        while let Ok(command) = rx.recv() {
            reject(command, &message);
        }
        return;
    }
    while let Ok(command) = rx.recv() {
        match command {
            Command::Shutdown => break,
            Command::Load(reply) => {
                let _ = reply.send(runtime.block_on(load(&pool, &workspace, None)));
            }
            Command::LoadVisible(as_of, reply) => {
                let _ = reply.send(runtime.block_on(load(&pool, &workspace, Some(as_of))));
            }
            Command::LoadNames(names, as_of, reply) => {
                let _ = reply.send(runtime.block_on(load_names(&pool, &workspace, &names, as_of)));
            }
            Command::LoadIncident(names, as_of, reply) => {
                let _ =
                    reply.send(runtime.block_on(load_incident(&pool, &workspace, &names, as_of)));
            }
            Command::LoadPairs(pairs, as_of, reply) => {
                let _ = reply.send(runtime.block_on(load_pairs(&pool, &workspace, &pairs, as_of)));
            }
            Command::LoadRanked(names, as_of, reply) => {
                let _ = reply
                    .send(runtime.block_on(load_ranked_incident(&pool, &workspace, &names, as_of)));
            }
            Command::LoadDegrees(names, as_of, reply) => {
                let _ =
                    reply.send(runtime.block_on(load_degrees(&pool, &workspace, &names, as_of)));
            }
            Command::TopGraph(nodes, edges, reply) => {
                let _ = reply.send(runtime.block_on(top_graph(&pool, &workspace, nodes, edges)));
            }
            Command::Save(entities, relations, reply) => {
                let _ =
                    reply.send(runtime.block_on(save(&pool, &workspace, &entities, &relations)));
            }
            Command::Delete(reply) => {
                let _ = reply.send(runtime.block_on(delete(&pool, &workspace)));
            }
        }
    }
}

fn reject(command: Command, message: &str) {
    let error = || Error::Message(message.to_string());
    match command {
        Command::Load(reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::LoadVisible(_, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::LoadNames(_, _, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::LoadIncident(_, _, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::LoadPairs(_, _, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::LoadRanked(_, _, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::LoadDegrees(_, _, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::TopGraph(_, _, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Save(_, _, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Delete(reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Shutdown => {}
    }
}

async fn connect(url: &str) -> Result<PgPool> {
    PgPoolOptions::new()
        .max_connections(2)
        .connect(url)
        .await
        .map_err(db_error)
}

async fn ensure_schema(pool: &PgPool) -> Result<()> {
    for statement in SCHEMA {
        sqlx::query(statement)
            .execute(pool)
            .await
            .map_err(db_error)?;
    }
    Ok(())
}

async fn load(
    pool: &PgPool,
    workspace: &str,
    as_of: Option<Date>,
) -> Result<(Vec<StoredEntity>, Vec<StoredRelation>)> {
    let (entity_sql, relation_sql, filter) = match as_of {
        Some(date) => (
            "select name, document_id, entity_type, description, source_ids, file_path,
                    valid_from, valid_to
             from rustrag_graph_occurrence
             where workspace = $1
               and (valid_from is null or valid_from <= $2)
               and (valid_to is null or $2 < valid_to)
             order by ord",
            "select src, tgt, document_id, description, keywords, weight, source_ids,
                    file_path, valid_from, valid_to
             from rustrag_graph_relation
             where workspace = $1
               and (valid_from is null or valid_from <= $2)
               and (valid_to is null or $2 < valid_to)
             order by ord",
            Some(date.to_string()),
        ),
        None => (
            "select name, document_id, entity_type, description, source_ids, file_path,
                    valid_from, valid_to
             from rustrag_graph_occurrence
             where workspace = $1
             order by ord",
            "select src, tgt, document_id, description, keywords, weight, source_ids,
                    file_path, valid_from, valid_to
             from rustrag_graph_relation
             where workspace = $1
             order by ord",
            None,
        ),
    };

    let mut entity_query = sqlx::query(entity_sql).bind(workspace);
    let mut relation_query = sqlx::query(relation_sql).bind(workspace);
    if let Some(filter) = &filter {
        entity_query = entity_query.bind(filter);
        relation_query = relation_query.bind(filter);
    }
    let entity_rows = entity_query.fetch_all(pool).await.map_err(db_error)?;
    let relation_rows = relation_query.fetch_all(pool).await.map_err(db_error)?;

    let mut entities = Vec::with_capacity(entity_rows.len());
    for row in entity_rows {
        entities.push(StoredEntity {
            name: row.try_get("name").map_err(db_error)?,
            document_id: row.try_get("document_id").map_err(db_error)?,
            entity_type: row.try_get("entity_type").map_err(db_error)?,
            description: row.try_get("description").map_err(db_error)?,
            source_ids: parse_list(row.try_get("source_ids").map_err(db_error)?)?,
            file_path: row.try_get("file_path").map_err(db_error)?,
            window: Window {
                valid_from: parse_date(row.try_get("valid_from").map_err(db_error)?)?,
                valid_to: parse_date(row.try_get("valid_to").map_err(db_error)?)?,
            },
        });
    }

    let mut relations = Vec::with_capacity(relation_rows.len());
    for row in relation_rows {
        relations.push(StoredRelation {
            src: row.try_get("src").map_err(db_error)?,
            tgt: row.try_get("tgt").map_err(db_error)?,
            document_id: row.try_get("document_id").map_err(db_error)?,
            description: row.try_get("description").map_err(db_error)?,
            keywords: row.try_get("keywords").map_err(db_error)?,
            weight: row.try_get("weight").map_err(db_error)?,
            source_ids: parse_list(row.try_get("source_ids").map_err(db_error)?)?,
            file_path: row.try_get("file_path").map_err(db_error)?,
            window: Window {
                valid_from: parse_date(row.try_get("valid_from").map_err(db_error)?)?,
                valid_to: parse_date(row.try_get("valid_to").map_err(db_error)?)?,
            },
        });
    }
    Ok((entities, relations))
}

/// Entity occurrences for the named entities only.
///
/// The query planner uses `rustrag_graph_occurrence_name`, so the cost is
/// proportional to the number of names, not to the corpus. Several rows may
/// share a name (one per document); the snapshot merges them exactly like a
/// full load does.
///
/// A hub is mentioned by thousands of documents. At most
/// [`MAX_OCCURRENCES_PER_NAME`] occurrences per name are returned, the earliest
/// by insertion order, so one hub cannot pull its whole history into memory.
/// (`DISTINCT ON (name)` would instead drop the source ids and descriptions of
/// every other document, and with them the chunks the entity is related to.)
async fn load_names(
    pool: &PgPool,
    workspace: &str,
    names: &[String],
    as_of: Option<Date>,
) -> Result<Vec<StoredEntity>> {
    if names.is_empty() {
        return Ok(Vec::new());
    }
    let (filter_sql, filter) = window_filter(as_of, 3, "");
    let sql = format!(
        "select name, document_id, entity_type, description, source_ids, file_path,
                valid_from, valid_to
         from (
             select name, document_id, entity_type, description, source_ids, file_path,
                    valid_from, valid_to, ord,
                    row_number() over (partition by name order by ord) as occurrence
             from rustrag_graph_occurrence
             where workspace = $1 and name = any($2) {filter_sql}
         ) occurrences
         where occurrence <= {MAX_OCCURRENCES_PER_NAME}
         order by ord"
    );
    let mut query = sqlx::query(&sql).bind(workspace).bind(names);
    if let Some(filter) = &filter {
        query = query.bind(filter);
    }
    let rows = query.fetch_all(pool).await.map_err(db_error)?;
    rows.iter().map(entity_from_row).collect()
}

/// SQL for the validity window on `as_of` and its bind value.
///
/// `n` is the parameter number of the date, `alias` the table prefix
/// (`""` or `"r."`) of the window columns.
fn window_filter(as_of: Option<Date>, n: usize, alias: &str) -> (String, Option<String>) {
    match as_of {
        Some(date) => (
            format!(
                "and ({alias}valid_from is null or {alias}valid_from <= ${n})
                 and ({alias}valid_to is null or ${n} < {alias}valid_to)"
            ),
            Some(date.to_string()),
        ),
        None => (String::new(), None),
    }
}

/// Relations with at least one endpoint among `names`.
///
/// Both `(workspace, src)` and `(workspace, tgt)` are indexed. The result is
/// one hop of the bounded graph view; retrieval uses
/// [`load_ranked_incident`] instead.
///
/// The edges of one name are bounded, not the result as a whole: every name
/// gets its heaviest edges (`weight desc`, then insertion order), and the share
/// of one name is [`INCIDENT_BUDGET`] divided by the number of names. A global
/// `limit` over `order by ord` kept the oldest edges of the first hub and
/// starved every other candidate. The rows come back in insertion order.
async fn load_incident(
    pool: &PgPool,
    workspace: &str,
    names: &[String],
    as_of: Option<Date>,
) -> Result<Vec<StoredRelation>> {
    if names.is_empty() {
        return Ok(Vec::new());
    }
    let per_name = (INCIDENT_BUDGET / names.len()).max(INCIDENT_MIN_PER_NAME) as i64;
    let (filter_sql, filter) = window_filter(as_of, 4, "");
    let side = |column: &str| {
        format!(
            "select r.key, r.ord, r.src, r.tgt, r.document_id, r.description, r.keywords,
                    r.weight, r.source_ids, r.file_path, r.valid_from, r.valid_to
             from unnest($2::text[]) as n(name)
             cross join lateral (
                 select key, ord, src, tgt, document_id, description, keywords, weight,
                        source_ids, file_path, valid_from, valid_to
                 from rustrag_graph_relation
                 where workspace = $1 and {column} = n.name {filter_sql}
                 order by weight desc, ord
                 limit $3
             ) r"
        )
    };
    let sql = format!(
        "select src, tgt, document_id, description, keywords, weight, source_ids,
                file_path, valid_from, valid_to
         from (
             select distinct on (key) *
             from ({} union all {}) edges
             order by key
         ) unique_edges
         order by ord",
        side("src"),
        side("tgt"),
    );
    let mut query = sqlx::query(&sql).bind(workspace).bind(names).bind(per_name);
    if let Some(filter) = &filter {
        query = query.bind(filter);
    }
    let rows = query.fetch_all(pool).await.map_err(db_error)?;
    rows.iter().map(relation_from_row).collect()
}

/// Incident edges of `names` ranked like the local branch of retrieval, and
/// the node degrees that ranking used.
///
/// Retrieval orders the edges of its entities by edge degree (the degrees of
/// both ends) and then by weight. For the edges of one name its own degree is
/// the same, so the order is the degree of the other end, then the merged
/// weight (the largest of the pair's rows), then insertion order. Every name
/// keeps its best [`INCIDENT_BUDGET`] / `names.len()` pairs (at least
/// [`INCIDENT_MIN_PER_NAME`]), so the top edges of the merged list are those of
/// the full graph as long as the list is not longer than that share. All rows
/// of a kept pair are returned, in insertion order, so the merged relation
/// carries every document's description and source chunks.
///
/// The pairs and the degrees of their ends are read over the covering endpoint
/// indexes; the degrees are returned for `names` and every neighbour.
async fn load_ranked_incident(
    pool: &PgPool,
    workspace: &str,
    names: &[String],
    as_of: Option<Date>,
) -> Result<RankedIncident> {
    if names.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let per_name = (INCIDENT_BUDGET / names.len()).max(INCIDENT_MIN_PER_NAME);
    let (filter_sql, filter) = window_filter(as_of, 3, "r.");
    let side = |column: &str, other: &str| {
        format!(
            "select n.name, r.{other} as other, r.weight, r.ord
             from unnest($2::text[]) as n(name)
             join rustrag_graph_relation r on r.workspace = $1 and r.{column} = n.name
             where true {filter_sql}"
        )
    };
    let sql = format!(
        "select name, other, max(weight) as weight, min(ord) as ord
         from ({} union all {}) edges
         group by name, other",
        side("src", "tgt"),
        side("tgt", "src"),
    );
    let mut query = sqlx::query(&sql).bind(workspace).bind(names);
    if let Some(filter) = &filter {
        query = query.bind(filter);
    }
    let rows = query.fetch_all(pool).await.map_err(db_error)?;
    let mut pairs: std::collections::HashMap<String, Vec<(String, f64, i64)>> =
        std::collections::HashMap::new();
    for row in &rows {
        let name: String = row.try_get("name").map_err(db_error)?;
        pairs.entry(name).or_default().push((
            row.try_get("other").map_err(db_error)?,
            row.try_get("weight").map_err(db_error)?,
            row.try_get("ord").map_err(db_error)?,
        ));
    }

    let mut degree_names: Vec<String> = names.to_vec();
    let mut seen: std::collections::HashSet<&str> = names.iter().map(String::as_str).collect();
    for edges in pairs.values() {
        for (other, _, _) in edges {
            if seen.insert(other.as_str()) {
                degree_names.push(other.clone());
            }
        }
    }
    let degrees = load_degrees(pool, workspace, &degree_names, as_of).await?;
    let degree: std::collections::HashMap<&str, usize> = degrees
        .iter()
        .map(|(name, degree)| (name.as_str(), *degree))
        .collect();

    let mut kept: Vec<(String, String)> = Vec::new();
    let mut kept_keys: std::collections::HashSet<(String, String)> =
        std::collections::HashSet::new();
    for name in names {
        let Some(edges) = pairs.get_mut(name) else {
            continue;
        };
        edges.sort_by(|left, right| {
            let left_degree = degree.get(left.0.as_str()).copied().unwrap_or(0);
            let right_degree = degree.get(right.0.as_str()).copied().unwrap_or(0);
            right_degree
                .cmp(&left_degree)
                .then_with(|| right.1.total_cmp(&left.1))
                .then_with(|| left.2.cmp(&right.2))
        });
        for (other, _, _) in edges.iter().take(per_name) {
            if kept_keys.insert(crate::retrieval::pair_key(name, other)) {
                kept.push((name.clone(), other.clone()));
            }
        }
    }
    let relations = load_pairs(pool, workspace, &kept, as_of).await?;
    Ok((relations, degrees))
}

/// Number of distinct neighbours of each of `names`: the node degree of the
/// merged graph (relations of one pair count once, a self-loop counts once).
///
/// The count runs in the database over the two endpoint indexes and transfers
/// one row per name, so it stays exact for a hub whose edges
/// [`load_incident`] only samples.
async fn load_degrees(
    pool: &PgPool,
    workspace: &str,
    names: &[String],
    as_of: Option<Date>,
) -> Result<Vec<(String, usize)>> {
    if names.is_empty() {
        return Ok(Vec::new());
    }
    let (filter_sql, filter) = window_filter(as_of, 3, "r.");
    let side = |column: &str, other: &str| {
        format!(
            "select n.name, r.{other} as other
             from unnest($2::text[]) as n(name)
             join rustrag_graph_relation r on r.workspace = $1 and r.{column} = n.name
             where true {filter_sql}"
        )
    };
    let sql = format!(
        // Byte order is enough to count distinct names and is much cheaper
        // than the database collation on Cyrillic text.
        "select name, count(distinct other collate \"C\") as degree
         from ({} union all {}) edges
         group by name",
        side("src", "tgt"),
        side("tgt", "src"),
    );
    let mut query = sqlx::query(&sql).bind(workspace).bind(names);
    if let Some(filter) = &filter {
        query = query.bind(filter);
    }
    let rows = query.fetch_all(pool).await.map_err(db_error)?;
    rows.iter()
        .map(|row| {
            let name: String = row.try_get("name").map_err(db_error)?;
            let degree: i64 = row.try_get("degree").map_err(db_error)?;
            Ok((name, usize::try_from(degree).unwrap_or(0)))
        })
        .collect()
}

/// Relations between the listed endpoint pairs, in either direction.
///
/// Both orientations of every pair are sent as two parallel arrays and joined
/// on `(src, tgt)`, so the `(workspace, src)` index drives the lookup and the
/// cost follows the number of pairs.
async fn load_pairs(
    pool: &PgPool,
    workspace: &str,
    pairs: &[(String, String)],
    as_of: Option<Date>,
) -> Result<Vec<StoredRelation>> {
    let mut seen = std::collections::HashSet::new();
    let mut sources: Vec<String> = Vec::new();
    let mut targets: Vec<String> = Vec::new();
    for (left, right) in pairs {
        for (src, tgt) in [(left, right), (right, left)] {
            if seen.insert((src.clone(), tgt.clone())) {
                sources.push(src.clone());
                targets.push(tgt.clone());
            }
        }
    }
    if sources.is_empty() {
        return Ok(Vec::new());
    }
    let (sql, filter) = match as_of {
        Some(date) => (
            "select r.src, r.tgt, r.document_id, r.description, r.keywords, r.weight,
                    r.source_ids, r.file_path, r.valid_from, r.valid_to
             from rustrag_graph_relation r
             join unnest($2::text[], $3::text[]) as p(src, tgt)
               on r.src = p.src and r.tgt = p.tgt
             where r.workspace = $1
               and (r.valid_from is null or r.valid_from <= $4)
               and (r.valid_to is null or $4 < r.valid_to)
             order by r.ord",
            Some(date.to_string()),
        ),
        None => (
            "select r.src, r.tgt, r.document_id, r.description, r.keywords, r.weight,
                    r.source_ids, r.file_path, r.valid_from, r.valid_to
             from rustrag_graph_relation r
             join unnest($2::text[], $3::text[]) as p(src, tgt)
               on r.src = p.src and r.tgt = p.tgt
             where r.workspace = $1
             order by r.ord",
            None,
        ),
    };
    let mut query = sqlx::query(sql)
        .bind(workspace)
        .bind(&sources)
        .bind(&targets);
    if let Some(filter) = &filter {
        query = query.bind(filter);
    }
    let rows = query.fetch_all(pool).await.map_err(db_error)?;
    rows.iter().map(relation_from_row).collect()
}

fn entity_from_row(row: &sqlx::postgres::PgRow) -> Result<StoredEntity> {
    Ok(StoredEntity {
        name: row.try_get("name").map_err(db_error)?,
        document_id: row.try_get("document_id").map_err(db_error)?,
        entity_type: row.try_get("entity_type").map_err(db_error)?,
        description: row.try_get("description").map_err(db_error)?,
        source_ids: parse_list(row.try_get("source_ids").map_err(db_error)?)?,
        file_path: row.try_get("file_path").map_err(db_error)?,
        window: Window {
            valid_from: parse_date(row.try_get("valid_from").map_err(db_error)?)?,
            valid_to: parse_date(row.try_get("valid_to").map_err(db_error)?)?,
        },
    })
}

fn relation_from_row(row: &sqlx::postgres::PgRow) -> Result<StoredRelation> {
    Ok(StoredRelation {
        src: row.try_get("src").map_err(db_error)?,
        tgt: row.try_get("tgt").map_err(db_error)?,
        document_id: row.try_get("document_id").map_err(db_error)?,
        description: row.try_get("description").map_err(db_error)?,
        keywords: row.try_get("keywords").map_err(db_error)?,
        weight: row.try_get("weight").map_err(db_error)?,
        source_ids: parse_list(row.try_get("source_ids").map_err(db_error)?)?,
        file_path: row.try_get("file_path").map_err(db_error)?,
        window: Window {
            valid_from: parse_date(row.try_get("valid_from").map_err(db_error)?)?,
            valid_to: parse_date(row.try_get("valid_to").map_err(db_error)?)?,
        },
    })
}

/// Bounded graph view: the best-connected entities and their incident edges.
///
/// The WebUI graph page needs a few hundred nodes, not the whole corpus. The
/// degrees are computed in SQL, so the transfer and the memory follow
/// `max_nodes`, not the number of stored rows.
async fn top_graph(
    pool: &PgPool,
    workspace: &str,
    max_nodes: usize,
    max_edges: usize,
) -> Result<(Vec<StoredEntity>, Vec<StoredRelation>)> {
    let name_rows = sqlx::query(
        "with endpoint as (
             select src as name from rustrag_graph_relation where workspace = $1
             union all
             select tgt as name from rustrag_graph_relation where workspace = $1
         )
         select name, count(*) as degree
         from endpoint
         group by name
         order by degree desc, name
         limit $2",
    )
    .bind(workspace)
    .bind(max_nodes as i64)
    .fetch_all(pool)
    .await
    .map_err(db_error)?;
    let names: Vec<String> = name_rows
        .iter()
        .map(|row| row.try_get("name").map_err(db_error))
        .collect::<std::result::Result<_, _>>()?;
    if names.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }

    let entity_rows = sqlx::query(
        "select name, document_id, entity_type, description, source_ids, file_path,
                valid_from, valid_to
         from rustrag_graph_occurrence
         where workspace = $1 and name = any($2)
         order by ord",
    )
    .bind(workspace)
    .bind(&names)
    .fetch_all(pool)
    .await
    .map_err(db_error)?;
    let relation_rows = sqlx::query(
        "select src, tgt, document_id, description, keywords, weight, source_ids,
                file_path, valid_from, valid_to
         from rustrag_graph_relation
         where workspace = $1 and (src = any($2) or tgt = any($2))
         order by ord
         limit $3",
    )
    .bind(workspace)
    .bind(&names)
    .bind(max_edges as i64)
    .fetch_all(pool)
    .await
    .map_err(db_error)?;

    let entities = entity_rows
        .iter()
        .map(entity_from_row)
        .collect::<Result<Vec<_>>>()?;
    let relations = relation_rows
        .iter()
        .map(relation_from_row)
        .collect::<Result<Vec<_>>>()?;
    Ok((entities, relations))
}

async fn save(
    pool: &PgPool,
    workspace: &str,
    entities: &[StoredEntity],
    relations: &[StoredRelation],
) -> Result<()> {
    let entity_keys = graph_keys::entity_keys(entities);
    let relation_keys = graph_keys::relation_keys(relations);
    let current_entities = read_state(pool, workspace, "rustrag_graph_occurrence").await?;
    let current_relations = read_state(pool, workspace, "rustrag_graph_relation").await?;
    let entity_plan = graph_keys::plan(&current_entities, &entity_keys);
    let relation_plan = graph_keys::plan(&current_relations, &relation_keys);
    if entity_plan.is_empty() && relation_plan.is_empty() {
        return Ok(());
    }
    let names = graph_keys::collect_names(entities, relations);
    let mut tx = pool.begin().await.map_err(db_error)?;
    delete_keys(
        &mut tx,
        workspace,
        "rustrag_graph_occurrence",
        &entity_plan.deletes,
    )
    .await?;
    delete_keys(
        &mut tx,
        workspace,
        "rustrag_graph_relation",
        &relation_plan.deletes,
    )
    .await?;
    insert_names(&mut tx, workspace, &names).await?;
    insert_entities(
        &mut tx,
        workspace,
        entities,
        &entity_keys,
        &entity_plan.creates,
    )
    .await?;
    insert_relations(
        &mut tx,
        workspace,
        relations,
        &relation_keys,
        &relation_plan.creates,
    )
    .await?;
    move_ordinals(
        &mut tx,
        workspace,
        "rustrag_graph_occurrence",
        &entity_plan.moves,
    )
    .await?;
    move_ordinals(
        &mut tx,
        workspace,
        "rustrag_graph_relation",
        &relation_plan.moves,
    )
    .await?;
    sqlx::query(
        "delete from rustrag_graph_entity as e
         where e.workspace = $1
           and not exists (select 1 from rustrag_graph_occurrence o
                           where o.workspace = e.workspace and o.name = e.name)
           and not exists (select 1 from rustrag_graph_relation r
                           where r.workspace = e.workspace
                             and (r.src = e.name or r.tgt = e.name))",
    )
    .bind(workspace)
    .execute(&mut *tx)
    .await
    .map_err(db_error)?;
    tx.commit().await.map_err(db_error)
}

async fn delete(pool: &PgPool, workspace: &str) -> Result<()> {
    let mut tx = pool.begin().await.map_err(db_error)?;
    for table in [
        "rustrag_graph_occurrence",
        "rustrag_graph_relation",
        "rustrag_graph_entity",
    ] {
        let statement = format!("delete from {table} where workspace = $1");
        sqlx::query(&statement)
            .bind(workspace)
            .execute(&mut *tx)
            .await
            .map_err(db_error)?;
    }
    tx.commit().await.map_err(db_error)
}

async fn read_state(
    pool: &PgPool,
    workspace: &str,
    table: &str,
) -> Result<Vec<(Option<String>, u64)>> {
    let statement = format!("select key, ord from {table} where workspace = $1");
    let rows = sqlx::query(&statement)
        .bind(workspace)
        .fetch_all(pool)
        .await
        .map_err(db_error)?;
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let key: String = row.try_get("key").map_err(db_error)?;
        let ord: i64 = row.try_get("ord").map_err(db_error)?;
        out.push((Some(key), ord.max(0) as u64));
    }
    Ok(out)
}

async fn delete_keys(
    tx: &mut Transaction<'_, Postgres>,
    workspace: &str,
    table: &str,
    keys: &[String],
) -> Result<()> {
    for chunk in keys.chunks(BATCH) {
        let statement = format!("delete from {table} where workspace = $1 and key = any($2)");
        sqlx::query(&statement)
            .bind(workspace)
            .bind(chunk.to_vec())
            .execute(&mut **tx)
            .await
            .map_err(db_error)?;
    }
    Ok(())
}

async fn insert_names(
    tx: &mut Transaction<'_, Postgres>,
    workspace: &str,
    names: &[String],
) -> Result<()> {
    for chunk in names.chunks(BATCH) {
        sqlx::query(
            "insert into rustrag_graph_entity (workspace, name)
             select $1, name from unnest($2::text[]) as t(name)
             on conflict do nothing",
        )
        .bind(workspace)
        .bind(chunk.to_vec())
        .execute(&mut **tx)
        .await
        .map_err(db_error)?;
    }
    Ok(())
}

async fn insert_entities(
    tx: &mut Transaction<'_, Postgres>,
    workspace: &str,
    entities: &[StoredEntity],
    keys: &[(String, usize)],
    creates: &[usize],
) -> Result<()> {
    for chunk in creates.chunks(BATCH) {
        let row_keys: Vec<String> = chunk.iter().map(|&ord| keys[ord].0.clone()).collect();
        let ords: Vec<i64> = chunk.iter().map(|&ord| ord as i64).collect();
        let names: Vec<String> = chunk
            .iter()
            .map(|&ord| entities[ord].name.clone())
            .collect();
        let documents: Vec<Option<String>> = chunk
            .iter()
            .map(|&ord| entities[ord].document_id.clone())
            .collect();
        let types: Vec<String> = chunk
            .iter()
            .map(|&ord| entities[ord].entity_type.clone())
            .collect();
        let descriptions: Vec<String> = chunk
            .iter()
            .map(|&ord| entities[ord].description.clone())
            .collect();
        let sources: Vec<String> = chunk
            .iter()
            .map(|&ord| json_list(&entities[ord].source_ids))
            .collect();
        let paths: Vec<String> = chunk
            .iter()
            .map(|&ord| entities[ord].file_path.clone())
            .collect();
        let from: Vec<Option<String>> = chunk
            .iter()
            .map(|&ord| entities[ord].window.valid_from.map(|date| date.to_string()))
            .collect();
        let to: Vec<Option<String>> = chunk
            .iter()
            .map(|&ord| entities[ord].window.valid_to.map(|date| date.to_string()))
            .collect();
        sqlx::query(
            "insert into rustrag_graph_occurrence
             (workspace, key, ord, name, document_id, entity_type, description,
              source_ids, file_path, valid_from, valid_to)
             select $1, key, ord, name, document_id, entity_type, description,
                    source_ids, file_path, valid_from, valid_to
             from unnest($2::text[], $3::bigint[], $4::text[], $5::text[], $6::text[],
                         $7::text[], $8::text[], $9::text[], $10::text[], $11::text[])
               as t(key, ord, name, document_id, entity_type, description,
                    source_ids, file_path, valid_from, valid_to)",
        )
        .bind(workspace)
        .bind(row_keys)
        .bind(ords)
        .bind(names)
        .bind(documents)
        .bind(types)
        .bind(descriptions)
        .bind(sources)
        .bind(paths)
        .bind(from)
        .bind(to)
        .execute(&mut **tx)
        .await
        .map_err(db_error)?;
    }
    Ok(())
}

async fn insert_relations(
    tx: &mut Transaction<'_, Postgres>,
    workspace: &str,
    relations: &[StoredRelation],
    keys: &[(String, usize)],
    creates: &[usize],
) -> Result<()> {
    for chunk in creates.chunks(BATCH) {
        let row_keys: Vec<String> = chunk.iter().map(|&ord| keys[ord].0.clone()).collect();
        let ords: Vec<i64> = chunk.iter().map(|&ord| ord as i64).collect();
        let srcs: Vec<String> = chunk
            .iter()
            .map(|&ord| relations[ord].src.clone())
            .collect();
        let tgts: Vec<String> = chunk
            .iter()
            .map(|&ord| relations[ord].tgt.clone())
            .collect();
        let documents: Vec<Option<String>> = chunk
            .iter()
            .map(|&ord| relations[ord].document_id.clone())
            .collect();
        let descriptions: Vec<String> = chunk
            .iter()
            .map(|&ord| relations[ord].description.clone())
            .collect();
        let keywords: Vec<String> = chunk
            .iter()
            .map(|&ord| relations[ord].keywords.clone())
            .collect();
        let weights: Vec<f64> = chunk.iter().map(|&ord| relations[ord].weight).collect();
        let sources: Vec<String> = chunk
            .iter()
            .map(|&ord| json_list(&relations[ord].source_ids))
            .collect();
        let paths: Vec<String> = chunk
            .iter()
            .map(|&ord| relations[ord].file_path.clone())
            .collect();
        let from: Vec<Option<String>> = chunk
            .iter()
            .map(|&ord| {
                relations[ord]
                    .window
                    .valid_from
                    .map(|date| date.to_string())
            })
            .collect();
        let to: Vec<Option<String>> = chunk
            .iter()
            .map(|&ord| relations[ord].window.valid_to.map(|date| date.to_string()))
            .collect();
        sqlx::query(
            "insert into rustrag_graph_relation
             (workspace, key, ord, src, tgt, document_id, description, keywords,
              weight, source_ids, file_path, valid_from, valid_to)
             select $1, key, ord, src, tgt, document_id, description, keywords,
                    weight, source_ids, file_path, valid_from, valid_to
             from unnest($2::text[], $3::bigint[], $4::text[], $5::text[], $6::text[],
                         $7::text[], $8::text[], $9::double precision[], $10::text[],
                         $11::text[], $12::text[], $13::text[])
               as t(key, ord, src, tgt, document_id, description, keywords,
                    weight, source_ids, file_path, valid_from, valid_to)",
        )
        .bind(workspace)
        .bind(row_keys)
        .bind(ords)
        .bind(srcs)
        .bind(tgts)
        .bind(documents)
        .bind(descriptions)
        .bind(keywords)
        .bind(weights)
        .bind(sources)
        .bind(paths)
        .bind(from)
        .bind(to)
        .execute(&mut **tx)
        .await
        .map_err(db_error)?;
    }
    Ok(())
}

async fn move_ordinals(
    tx: &mut Transaction<'_, Postgres>,
    workspace: &str,
    table: &str,
    moves: &[(String, usize)],
) -> Result<()> {
    if moves.is_empty() {
        return Ok(());
    }
    for chunk in moves.chunks(BATCH) {
        let keys: Vec<String> = chunk.iter().map(|(key, _)| key.clone()).collect();
        let ords: Vec<i64> = chunk.iter().map(|(_, ord)| *ord as i64).collect();
        let statement = format!(
            "update {table} as t set ord = m.ord
             from unnest($2::text[], $3::bigint[]) as m(key, ord)
             where t.workspace = $1 and t.key = m.key"
        );
        sqlx::query(&statement)
            .bind(workspace)
            .bind(keys)
            .bind(ords)
            .execute(&mut **tx)
            .await
            .map_err(db_error)?;
    }
    Ok(())
}

fn json_list(values: &[String]) -> String {
    serde_json::to_string(values).unwrap_or_else(|_| "[]".to_string())
}

fn parse_list(text: String) -> Result<Vec<String>> {
    serde_json::from_str(&text)
        .map_err(|error| Error::Message(format!("stored source_ids are not a JSON array: {error}")))
}

fn parse_date(value: Option<String>) -> Result<Option<Date>> {
    match value {
        Some(text) if !text.is_empty() => Ok(Some(Date::parse(&text)?)),
        _ => Ok(None),
    }
}

fn db_error(error: sqlx::Error) -> Error {
    Error::Message(format!("postgres graph: {error}"))
}

/// Hides the password of a connection URL.
pub(super) fn redact_url(url: &str) -> String {
    let Some(scheme_end) = url.find("://") else {
        return url.to_string();
    };
    let prefix = &url[..scheme_end + 3];
    let rest = &url[scheme_end + 3..];
    let Some(at) = rest.find('@') else {
        return url.to_string();
    };
    let authority = &rest[..at];
    let Some(colon) = authority.find(':') else {
        return url.to_string();
    };
    format!("{prefix}{}:***{}", &authority[..colon], &rest[at..])
}

/// Removes the password from a driver error message.
pub(super) fn redact_secret(message: &str, url: &str) -> String {
    match url_password(url) {
        Some(password) if !password.is_empty() => message.replace(&password, "***"),
        _ => message.to_string(),
    }
}

fn url_password(url: &str) -> Option<String> {
    let rest = url.split("://").nth(1)?;
    let authority = rest.split(['/', '?']).next()?;
    let credentials = authority.split('@').next()?;
    let mut parts = credentials.splitn(2, ':');
    parts.next()?;
    parts.next().map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redaction_hides_the_password() {
        let url = "postgres://user:s3cret@host:5432/db";
        assert_eq!(redact_url(url), "postgres://user:***@host:5432/db");
        assert_eq!(
            redact_secret("could not connect with s3cret", url),
            "could not connect with ***"
        );
        assert_eq!(redact_url("postgres://host/db"), "postgres://host/db");
    }

    /// Live check of the hub-bounded reads; skipped without a database.
    ///
    /// `RUSTRAG_TEST_PG_URL` points at a throwaway PostgreSQL; the test works
    /// in its own workspace key and removes it afterwards.
    #[test]
    fn hub_reads_are_bounded_and_degrees_exact() {
        let Ok(url) = std::env::var("RUSTRAG_TEST_PG_URL") else {
            eprintln!("skipping: set RUSTRAG_TEST_PG_URL to a PostgreSQL URL");
            return;
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let pool = connect(&url).await.unwrap();
            ensure_schema(&pool).await.unwrap();
            let workspace = format!("hub-test-{}", std::process::id());
            let _ = delete(&pool, &workspace).await;

            let entities: Vec<StoredEntity> = (0..1500)
                .map(|index| StoredEntity {
                    name: "hub".into(),
                    document_id: Some(format!("d{index}")),
                    description: format!("occurrence {index}"),
                    ..StoredEntity::default()
                })
                .collect();
            let mut relations: Vec<StoredRelation> = Vec::new();
            for index in 0..300 {
                // Two documents state the same pair: one neighbour, two rows.
                for document in ["d0", "d1"] {
                    relations.push(StoredRelation {
                        src: "hub".into(),
                        tgt: format!("leaf{index:03}"),
                        document_id: Some(document.into()),
                        weight: f64::from(index + 1),
                        ..StoredRelation::default()
                    });
                }
            }
            relations.push(StoredRelation {
                src: "old".into(),
                tgt: "hub".into(),
                document_id: Some("d0".into()),
                weight: 1000.0,
                window: Window {
                    valid_from: None,
                    valid_to: Some(Date::parse("2020-01-01").unwrap()),
                },
                ..StoredRelation::default()
            });
            relations.push(StoredRelation {
                src: "hub".into(),
                tgt: "hub".into(),
                document_id: Some("d0".into()),
                weight: 1.0,
                ..StoredRelation::default()
            });
            // The five lightest leaves are the best connected ones.
            for leaf in 0..5 {
                for extra in 0..3 {
                    relations.push(StoredRelation {
                        src: format!("extra{leaf}{extra}"),
                        tgt: format!("leaf{leaf:03}"),
                        document_id: Some("d0".into()),
                        ..StoredRelation::default()
                    });
                }
            }
            save(&pool, &workspace, &entities, &relations)
                .await
                .unwrap();
            let today = Some(Date::parse("2024-01-01").unwrap());

            // Occurrences per name are capped, earliest first.
            let found = load_names(&pool, &workspace, &["hub".to_string()], today)
                .await
                .unwrap();
            assert_eq!(found.len(), MAX_OCCURRENCES_PER_NAME);
            assert_eq!(found[0].description, "occurrence 0");

            // A lone hub gets the whole budget; with many names the heaviest
            // edges of the hub survive and the others are not starved.
            let all = load_incident(&pool, &workspace, &["hub".to_string()], today)
                .await
                .unwrap();
            assert_eq!(all.len(), 601);
            let mut names: Vec<String> = vec!["hub".into(), "leaf000".into()];
            names.extend((0..700).map(|index| format!("ghost{index}")));
            let capped = load_incident(&pool, &workspace, &names, today)
                .await
                .unwrap();
            // The share of one name is 10000 / 702 = 14, raised to the floor.
            let from_hub: Vec<&StoredRelation> = capped
                .iter()
                .filter(|edge| edge.tgt != "hub" && edge.tgt != "leaf000")
                .collect();
            // 16 rows = the 8 heaviest pairs, two documents each.
            assert_eq!(from_hub.len(), INCIDENT_MIN_PER_NAME);
            let lightest = from_hub
                .iter()
                .map(|edge| edge.weight)
                .fold(f64::MAX, f64::min);
            assert_eq!(lightest, 293.0);
            // The edge of the other candidate is kept although the hub is full.
            assert!(capped.iter().any(|edge| edge.tgt == "leaf000"));
            // Insertion order is preserved in the result.
            let positions: Vec<usize> = capped
                .iter()
                .map(|edge| {
                    relations
                        .iter()
                        .position(|row| {
                            row.src == edge.src
                                && row.tgt == edge.tgt
                                && row.document_id == edge.document_id
                        })
                        .unwrap()
                })
                .collect();
            assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));

            // Degrees count distinct neighbours: 300 leaves and the self-loop;
            // the ended relation counts only without a date.
            let degrees = load_degrees(
                &pool,
                &workspace,
                &["hub".into(), "leaf007".into(), "old".into(), "ghost".into()],
                today,
            )
            .await
            .unwrap();
            let degree = |name: &str| {
                degrees
                    .iter()
                    .find(|(candidate, _)| candidate == name)
                    .map(|(_, degree)| *degree)
            };
            assert_eq!(degree("hub"), Some(301));
            assert_eq!(degree("leaf007"), Some(1));
            assert_eq!(degree("old"), None);
            assert_eq!(degree("ghost"), None);
            let history = load_degrees(&pool, &workspace, &["hub".into(), "old".into()], None)
                .await
                .unwrap();
            assert!(history.contains(&("hub".to_string(), 302)));
            assert!(history.contains(&("old".to_string(), 1)));

            // Ranked like retrieval: the degree of the other end first (the
            // self-loop, then the five connected leaves), then the weight.
            let mut names: Vec<String> = vec!["hub".into()];
            names.extend((0..700).map(|index| format!("ghost{index}")));
            let (ranked, degrees) = load_ranked_incident(&pool, &workspace, &names, today)
                .await
                .unwrap();
            let ends: Vec<String> = ranked
                .iter()
                .map(|edge| edge.tgt.clone())
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect();
            let mut expected: Vec<String> = vec!["hub".into()];
            expected.extend((0..5).map(|leaf| format!("leaf{leaf:03}")));
            expected.extend((290..300).map(|leaf| format!("leaf{leaf:03}")));
            expected.sort();
            assert_eq!(ends, expected);
            // Every row of a kept pair, in insertion order.
            assert_eq!(ranked.len(), 1 + 15 * 2);
            assert!(ranked.windows(2).all(|pair| {
                let position = |edge: &StoredRelation| {
                    relations.iter().position(|row| {
                        row.src == edge.src
                            && row.tgt == edge.tgt
                            && row.document_id == edge.document_id
                    })
                };
                position(&pair[0]) < position(&pair[1])
            }));
            let degree = |name: &str| {
                degrees
                    .iter()
                    .find(|(candidate, _)| candidate == name)
                    .map(|(_, degree)| *degree)
            };
            assert_eq!(degree("hub"), Some(301));
            assert_eq!(degree("leaf000"), Some(4));
            assert_eq!(degree("leaf299"), Some(1));

            delete(&pool, &workspace).await.unwrap();
        });
    }

    #[test]
    fn lists_round_trip() {
        let values = vec!["a".to_string(), "b".to_string()];
        assert_eq!(parse_list(json_list(&values)).unwrap(), values);
        assert!(parse_list("{".to_string()).is_err());
    }
}
