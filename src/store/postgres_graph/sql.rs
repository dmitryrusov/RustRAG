//! SQL and the writer thread for the PostgreSQL graph store.

use std::collections::HashMap;
use std::sync::mpsc::Receiver;

use sqlx::postgres::{PgPool, PgPoolOptions};
use sqlx::{Postgres, Row, Transaction};

use crate::edition::Date;
use crate::error::{Error, Result};
use crate::store::graph_keys;
use crate::store::records::{StoredEntity, StoredRelation, Window};

use super::{Command, GraphBaseline, GraphChanges, LoadedGraph, RankedIncident};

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
    // Node degree (distinct neighbours over every stored edge), kept by
    // `save` for the names whose edges it changed. The WebUI overview and the
    // popular labels read the top of it instead of grouping every edge.
    "create table if not exists rustrag_graph_degree (
        workspace text not null,
        name text not null,
        degree bigint not null,
        primary key (workspace, name)
    )",
    // One row per workspace, bumped by every save. A process keeps the keys
    // it loaded or saved and plans the next save against them; a version
    // that moved means another process wrote the graph in between.
    "create table if not exists rustrag_graph_state (
        workspace text primary key,
        version bigint not null
    )",
    "create index if not exists rustrag_graph_degree_rank
        on rustrag_graph_degree (workspace, degree desc, name collate \"C\")",
    // The id of the workspace that owns the key (see `store::owner`); null for
    // a graph written before the check, which its workspace adopts.
    "alter table rustrag_graph_state add column if not exists owner text",
];

/// Statements that speed up the name search but need the `pg_trgm`
/// extension. A database where it cannot be installed still answers the
/// search, by a scan of the workspace's names.
const SEARCH_INDEX: &[&str] = &[
    "create extension if not exists pg_trgm",
    "create index if not exists rustrag_graph_occurrence_search
        on rustrag_graph_occurrence using gin ((translate(lower(name), 'ёabcehkmoptxy', 'еавсенкмортху')) gin_trgm_ops)",
];

/// The search form of a name; the same fold as `graph_names::normalize` and
/// the expression of `rustrag_graph_occurrence_search`.
const SEARCH_NAME: &str = "translate(lower(name), 'ёabcehkmoptxy', 'еавсенкмортху')";

pub(super) fn worker(url: String, workspace: String, rx: Receiver<Command>) {
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            let message = format!("cannot start the PostgreSQL graph runtime: {error}");
            reject_until_shutdown(&rx, &message);
            return;
        }
    };
    let pool = match runtime.block_on(connect(&url)) {
        Ok(pool) => pool,
        Err(error) => {
            let message = redact_secret(&error.to_string(), &url);
            reject_until_shutdown(&rx, &message);
            return;
        }
    };
    let ready = runtime.block_on(async {
        ensure_schema(&pool).await?;
        ensure_degrees(&pool, &workspace).await
    });
    if let Err(error) = ready {
        let message = redact_secret(&error.to_string(), &url);
        reject_until_shutdown(&rx, &message);
        return;
    }
    while let Ok(command) = rx.recv() {
        match command {
            Command::Shutdown => break,
            Command::Load(reply) => {
                let _ = reply.send(runtime.block_on(load_all(&pool, &workspace)));
            }
            Command::LoadVisible(as_of, reply) => {
                let _ = reply.send(
                    runtime
                        .block_on(load(&pool, &workspace, Some(as_of)))
                        .map(|(entities, relations, _)| (entities, relations)),
                );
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
            Command::TopNames(limit, as_of, reply) => {
                let _ = reply.send(runtime.block_on(top_names(&pool, &workspace, limit, as_of)));
            }
            Command::SearchNames(query, tokens, limit, as_of, reply) => {
                let _ = reply.send(runtime.block_on(search_names(
                    &pool, &workspace, &query, &tokens, limit, as_of,
                )));
            }
            Command::Labels(as_of, reply) => {
                let _ = reply.send(runtime.block_on(labels(&pool, &workspace, as_of)));
            }
            Command::Save(entities, relations, reply) => {
                let _ =
                    reply.send(runtime.block_on(save(&pool, &workspace, &entities, &relations)));
            }
            Command::Apply(changes, reply) => {
                let _ = reply.send(runtime.block_on(apply(&pool, &workspace, &changes)));
            }
            Command::Delete(reply) => {
                let _ = reply.send(runtime.block_on(delete(&pool, &workspace)));
            }
            Command::Claim(owner, fresh, reply) => {
                let _ = reply.send(runtime.block_on(claim(&pool, &workspace, &owner, fresh)));
            }
        }
    }
}

/// Answer every command with `message` until the store shuts the thread down.
///
/// The store's `Drop` sends `Shutdown` and then joins the thread while it
/// still holds the sender, so waiting for the channel to close would hang it.
fn reject_until_shutdown(rx: &Receiver<Command>, message: &str) {
    while let Ok(command) = rx.recv() {
        if matches!(command, Command::Shutdown) {
            break;
        }
        reject(command, message);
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
        Command::TopNames(_, _, reply) | Command::Labels(_, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::SearchNames(_, _, _, _, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Save(_, _, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Apply(_, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Delete(reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Claim(_, _, reply) => {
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

/// Key of the advisory lock that serializes the schema statements.
const SCHEMA_LOCK: i64 = 0x7275_7374_7261_6701;

/// Create the tables, under a lock: two processes that create them together
/// on an empty database fail on a duplicate catalog row (`pg_type`), and the
/// loser would not start.
async fn ensure_schema(pool: &PgPool) -> Result<()> {
    let mut connection = pool.acquire().await.map_err(db_error)?;
    sqlx::query("select pg_advisory_lock($1)")
        .bind(SCHEMA_LOCK)
        .execute(&mut *connection)
        .await
        .map_err(db_error)?;
    let created = create_schema(&mut connection).await;
    // The lock belongs to the connection, which goes back to the pool.
    let unlocked = sqlx::query("select pg_advisory_unlock($1)")
        .bind(SCHEMA_LOCK)
        .execute(&mut *connection)
        .await;
    created?;
    unlocked.map_err(db_error)?;
    Ok(())
}

async fn create_schema(connection: &mut sqlx::PgConnection) -> Result<()> {
    for statement in SCHEMA {
        sqlx::query(statement)
            .execute(&mut *connection)
            .await
            .map_err(db_error)?;
    }
    for statement in SEARCH_INDEX {
        // Optional: a role without CREATE on the database cannot install
        // the extension; the search works without it.
        if sqlx::query(statement)
            .execute(&mut *connection)
            .await
            .is_err()
        {
            break;
        }
    }
    Ok(())
}

/// Serializes the degree upkeep of one workspace: `save` and the first fill
/// count edges that the other may be changing.
async fn lock_degrees(tx: &mut Transaction<'_, Postgres>, workspace: &str) -> Result<()> {
    sqlx::query("select pg_advisory_xact_lock(hashtextextended('rustrag_graph_degree:' || $1, 0))")
        .bind(workspace)
        .execute(&mut **tx)
        .await
        .map_err(db_error)?;
    Ok(())
}

/// Fill the degree table of a workspace saved before it existed.
///
/// A phantom (a name with no entity of its own, see `crate::entity`) has no degree,
/// and an edge to a phantom does not count toward the degree of a name.
///
/// A workspace with edges and no degree row was written by an older
/// release; the fill groups its edges once. Every later save keeps the table
/// current.
async fn ensure_degrees(pool: &PgPool, workspace: &str) -> Result<()> {
    let missing: bool = sqlx::query_scalar(
        "select exists (select 1 from rustrag_graph_relation where workspace = $1)
            and not exists (select 1 from rustrag_graph_degree where workspace = $1)",
    )
    .bind(workspace)
    .fetch_one(pool)
    .await
    .map_err(db_error)?;
    if !missing {
        return Ok(());
    }
    let mut tx = pool.begin().await.map_err(db_error)?;
    lock_degrees(&mut tx, workspace).await?;
    sqlx::query(
        "insert into rustrag_graph_degree (workspace, name, degree)
         select $1, name, count(distinct other collate \"C\")
         from (
             select src as name, tgt as other from rustrag_graph_relation where workspace = $1
             union all
             select tgt, src from rustrag_graph_relation where workspace = $1
         ) edges
         where not exists (select 1 from rustrag_graph_degree where workspace = $1)
         and exists (select 1 from rustrag_graph_occurrence o where o.workspace = $1 and o.name = edges.name and o.entity_type <> $2)
         and exists (select 1 from rustrag_graph_occurrence o where o.workspace = $1 and o.name = edges.other and o.entity_type <> $2)
         group by name",
    )
    .bind(workspace)
    .bind(crate::entity::PHANTOM_ENTITY_TYPE)
    .execute(&mut *tx)
    .await
    .map_err(db_error)?;
    tx.commit().await.map_err(db_error)
}

/// Recount the degrees of `names` inside a save.
async fn refresh_degrees(
    tx: &mut Transaction<'_, Postgres>,
    workspace: &str,
    names: &[String],
) -> Result<()> {
    for chunk in names.chunks(BATCH) {
        sqlx::query("delete from rustrag_graph_degree where workspace = $1 and name = any($2)")
            .bind(workspace)
            .bind(chunk.to_vec())
            .execute(&mut **tx)
            .await
            .map_err(db_error)?;
        sqlx::query(
            "insert into rustrag_graph_degree (workspace, name, degree)
             select $1, name, count(distinct other collate \"C\")
             from (
                 select r.src as name, r.tgt as other
                 from unnest($2::text[]) as n(name)
                 join rustrag_graph_relation r on r.workspace = $1 and r.src = n.name
                 union all
                 select r.tgt, r.src
                 from unnest($2::text[]) as n(name)
                 join rustrag_graph_relation r on r.workspace = $1 and r.tgt = n.name
             ) edges
             where exists (select 1 from rustrag_graph_occurrence o where o.workspace = $1 and o.name = edges.name and o.entity_type <> $3)
             and exists (select 1 from rustrag_graph_occurrence o where o.workspace = $1 and o.name = edges.other and o.entity_type <> $3)
             group by name",
        )
        .bind(workspace)
        .bind(chunk.to_vec())
        .bind(crate::entity::PHANTOM_ENTITY_TYPE)
        .execute(&mut **tx)
        .await
        .map_err(db_error)?;
    }
    Ok(())
}

/// Every record with the stored keys and ordinals, read after the version: a
/// save that lands in between leaves a version that is too old, which only
/// costs the next save a full read.
async fn load_all(pool: &PgPool, workspace: &str) -> Result<LoadedGraph> {
    let mut tx = pool.begin().await.map_err(db_error)?;
    let version = read_version(&mut tx, workspace).await?;
    tx.commit().await.map_err(db_error)?;
    let (entities, relations, (entity_keys, relation_keys)) = load(pool, workspace, None).await?;
    let baseline = GraphBaseline {
        version,
        entities: entity_keys.into_iter().collect(),
        relations: relation_keys.into_iter().collect(),
    };
    Ok((entities, relations, Some(baseline)))
}

/// Stored `(key, ord)` of the loaded entity and relation rows.
type LoadedKeys = (Vec<(String, u64)>, Vec<(String, u64)>);

async fn load(
    pool: &PgPool,
    workspace: &str,
    as_of: Option<Date>,
) -> Result<(Vec<StoredEntity>, Vec<StoredRelation>, LoadedKeys)> {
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
            "select key, ord, name, document_id, entity_type, description, source_ids,
                    file_path, valid_from, valid_to
             from rustrag_graph_occurrence
             where workspace = $1
             order by ord",
            "select key, ord, src, tgt, document_id, description, keywords, weight,
                    source_ids, file_path, valid_from, valid_to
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

    let with_keys = as_of.is_none();
    let key_of = |row: &sqlx::postgres::PgRow| -> Result<Option<(String, u64)>> {
        if !with_keys {
            return Ok(None);
        }
        let key: String = row.try_get("key").map_err(db_error)?;
        let ord: i64 = row.try_get("ord").map_err(db_error)?;
        Ok(Some((key, ord.max(0) as u64)))
    };
    let mut entity_keys = Vec::new();
    let mut relation_keys = Vec::new();
    let mut entities = Vec::with_capacity(entity_rows.len());
    for row in entity_rows {
        entity_keys.extend(key_of(&row)?);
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
        relation_keys.extend(key_of(&row)?);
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
    Ok((entities, relations, (entity_keys, relation_keys)))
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

/// Entity names in force on `as_of`, best connected first.
///
/// The rank index of `rustrag_graph_degree` is read from the top and stops at
/// `limit` names that have an occurrence in force, so the cost does not grow
/// with the number of edges. Names without an edge are not listed.
async fn top_names(
    pool: &PgPool,
    workspace: &str,
    limit: usize,
    as_of: Date,
) -> Result<Vec<String>> {
    let (filter_sql, filter) = window_filter(Some(as_of), 3, "o.");
    let sql = format!(
        "select d.name
         from rustrag_graph_degree d
         where d.workspace = $1
           and exists (select 1 from rustrag_graph_occurrence o
                       where o.workspace = $1 and o.name = d.name {filter_sql})
         order by d.degree desc, d.name collate \"C\"
         limit $2"
    );
    sqlx::query_scalar::<_, String>(&sql)
        .bind(workspace)
        .bind(limit as i64)
        .bind(filter)
        .fetch_all(pool)
        .await
        .map_err(db_error)
}

/// Escape `LIKE` wildcards so a search word matches literally.
fn like_pattern(token: &str) -> String {
    let mut pattern = String::from("%");
    for character in token.chars() {
        if matches!(character, '\\' | '%' | '_') {
            pattern.push('\\');
        }
        pattern.push(character);
    }
    pattern.push('%');
    pattern
}

/// Entity names in force on `as_of` that contain a word of the normalized
/// `query`, ranked like the in-memory search: the exact name, then names with
/// every word, then names with some, each group in byte order.
///
/// With `pg_trgm` the words are looked up in a trigram index of the folded
/// names; the words are joined with `or` so that the index can serve each.
async fn search_names(
    pool: &PgPool,
    workspace: &str,
    query: &str,
    tokens: &[String],
    limit: usize,
    as_of: Date,
) -> Result<Vec<String>> {
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    let first = 4;
    let date = first + tokens.len();
    let any: Vec<String> = (0..tokens.len())
        .map(|index| format!("{SEARCH_NAME} like ${}", first + index))
        .collect();
    let all: Vec<String> = (0..tokens.len())
        .map(|index| format!("folded like ${}", first + index))
        .collect();
    let (filter_sql, filter) = window_filter(Some(as_of), date, "");
    let sql = format!(
        "select name
         from (
             select name,
                    min(case when folded = $2 then 0 when {all} then 1 else 2 end) as rank
             from (
                 select name, {SEARCH_NAME} as folded
                 from rustrag_graph_occurrence
                 where workspace = $1 and ({any}) {filter_sql}
             ) matches
             group by name
         ) ranked
         order by rank, name collate \"C\"
         limit $3",
        all = all.join(" and "),
        any = any.join(" or "),
    );
    let mut statement = sqlx::query_scalar::<_, String>(&sql)
        .bind(workspace)
        .bind(query)
        .bind(limit as i64);
    for token in tokens {
        statement = statement.bind(like_pattern(token));
    }
    statement
        .bind(filter)
        .fetch_all(pool)
        .await
        .map_err(db_error)
}

/// Distinct entity names in force on `as_of`, in byte order.
async fn labels(pool: &PgPool, workspace: &str, as_of: Date) -> Result<Vec<String>> {
    let (filter_sql, filter) = window_filter(Some(as_of), 2, "");
    let sql = format!(
        "select name
         from (select distinct name from rustrag_graph_occurrence
               where workspace = $1 {filter_sql}) names
         order by name collate \"C\""
    );
    sqlx::query_scalar::<_, String>(&sql)
        .bind(workspace)
        .bind(filter)
        .fetch_all(pool)
        .await
        .map_err(db_error)
}

/// Reconcile the stored graph with `entities` and `relations` by reading every
/// stored key: the first save of a process, or one after another process
/// wrote the graph. Returns the keys and ordinals now stored.
async fn save(
    pool: &PgPool,
    workspace: &str,
    entities: &[StoredEntity],
    relations: &[StoredRelation],
) -> Result<GraphBaseline> {
    let entity_keys = graph_keys::entity_keys(entities);
    let relation_keys = graph_keys::relation_keys(relations);
    let mut tx = pool.begin().await.map_err(db_error)?;
    // The lock comes before the read: a concurrent save cannot change the
    // keys between the plan and the writes.
    lock_degrees(&mut tx, workspace).await?;
    let mut version = read_version(&mut tx, workspace).await?;
    let current_entities = read_state(&mut tx, workspace, "rustrag_graph_occurrence").await?;
    let current_relations = read_state(&mut tx, workspace, "rustrag_graph_relation").await?;
    let entity_plan = graph_keys::plan(&current_entities, &entity_keys);
    let relation_plan = graph_keys::plan(&current_relations, &relation_keys);
    if !entity_plan.is_empty() || !relation_plan.is_empty() || version == 0 {
        let mut changes = GraphChanges::from_plans(
            entities,
            relations,
            (&entity_keys, &entity_plan),
            (&relation_keys, &relation_plan),
        );
        // Every name, not only those of the new rows: this path also repairs
        // a name table that lost rows.
        changes.names = graph_keys::collect_names(entities, relations);
        write_changes(&mut tx, workspace, &changes).await?;
        version = bump_version(&mut tx, workspace).await?;
    }
    tx.commit().await.map_err(db_error)?;
    Ok(GraphBaseline {
        version,
        entities: keyed_ords(entity_keys, &entity_plan.ords),
        relations: keyed_ords(relation_keys, &relation_plan.ords),
    })
}

fn keyed_ords(keys: Vec<(String, usize)>, ords: &[u64]) -> HashMap<String, u64> {
    keys.into_iter()
        .zip(ords)
        .map(|((key, _), ord)| (key, *ord))
        .collect()
}

/// Write changes planned against the stored version `changes.expect_version`.
///
/// `None` when the graph has another version: a different process saved it
/// since, and the caller falls back to [`save`].
async fn apply(pool: &PgPool, workspace: &str, changes: &GraphChanges) -> Result<Option<i64>> {
    let mut tx = pool.begin().await.map_err(db_error)?;
    lock_degrees(&mut tx, workspace).await?;
    if Some(read_version(&mut tx, workspace).await?) != changes.expect_version {
        // Explicitly: a dropped transaction is rolled back only when its
        // connection is used again, and until then it keeps the advisory lock
        // that the full save which follows waits for.
        tx.rollback().await.map_err(db_error)?;
        return Ok(None);
    }
    write_changes(&mut tx, workspace, changes).await?;
    let version = bump_version(&mut tx, workspace).await?;
    tx.commit().await.map_err(db_error)?;
    Ok(Some(version))
}

/// Version of the stored graph; 0 when no save of this release wrote it.
async fn read_version(tx: &mut Transaction<'_, Postgres>, workspace: &str) -> Result<i64> {
    let version: Option<i64> =
        sqlx::query_scalar("select version from rustrag_graph_state where workspace = $1")
            .bind(workspace)
            .fetch_optional(&mut **tx)
            .await
            .map_err(db_error)?;
    Ok(version.unwrap_or(0))
}

async fn bump_version(tx: &mut Transaction<'_, Postgres>, workspace: &str) -> Result<i64> {
    sqlx::query_scalar(
        "insert into rustrag_graph_state (workspace, version) values ($1, 1)
         on conflict (workspace) do update set version = rustrag_graph_state.version + 1
         returning version",
    )
    .bind(workspace)
    .fetch_one(&mut **tx)
    .await
    .map_err(db_error)
}

/// Deletes, inserts and ordinal moves of one save, with the degree upkeep.
async fn write_changes(
    tx: &mut Transaction<'_, Postgres>,
    workspace: &str,
    changes: &GraphChanges,
) -> Result<()> {
    let mut released = delete_occurrence_keys(tx, workspace, &changes.entity_deletes).await?;
    let mut touched = delete_relation_keys(tx, workspace, &changes.relation_deletes).await?;
    released.extend(touched.iter().cloned());
    for (_, _, relation) in &changes.relation_creates {
        touched.insert(relation.src.clone());
        touched.insert(relation.tgt.clone());
    }
    insert_names(tx, workspace, &changes.names).await?;
    insert_entities(tx, workspace, &changes.entity_creates).await?;
    insert_relations(tx, workspace, &changes.relation_creates).await?;
    move_ordinals(
        tx,
        workspace,
        "rustrag_graph_occurrence",
        &changes.entity_moves,
    )
    .await?;
    move_ordinals(
        tx,
        workspace,
        "rustrag_graph_relation",
        &changes.relation_moves,
    )
    .await?;
    let touched: Vec<String> = touched.into_iter().collect();
    refresh_degrees(tx, workspace, &touched).await?;
    // Only a name whose rows this save deleted can be left without any; the
    // candidates drive the lookups, so the cost does not depend on the size
    // of the graph or on its statistics (an anti-join over every name was
    // planned as a nested loop over all edges on a freshly written graph).
    let released: Vec<String> = released.into_iter().collect();
    for chunk in released.chunks(BATCH) {
        sqlx::query(
            "delete from rustrag_graph_entity as e
             where e.workspace = $1 and e.name = any($2)
               and not exists (select 1 from rustrag_graph_occurrence o
                               where o.workspace = $1 and o.name = e.name)
               and not exists (select 1 from rustrag_graph_relation r
                               where r.workspace = $1 and r.src = e.name)
               and not exists (select 1 from rustrag_graph_relation r
                               where r.workspace = $1 and r.tgt = e.name)",
        )
        .bind(workspace)
        .bind(chunk.to_vec())
        .execute(&mut **tx)
        .await
        .map_err(db_error)?;
    }
    Ok(())
}

/// Make sure the graph key belongs to the workspace `owner`, and record it
/// when the key has no owner.
///
/// Runs under the same lock as the degree upkeep, so a concurrent save of the
/// key cannot slip between the check and the record. `fresh` is true when
/// `meta.json` did not name the graph before.
async fn claim(pool: &PgPool, workspace: &str, owner: &str, fresh: bool) -> Result<()> {
    let mut tx = pool.begin().await.map_err(db_error)?;
    lock_degrees(&mut tx, workspace).await?;
    let recorded: Option<Option<String>> =
        sqlx::query_scalar("select owner from rustrag_graph_state where workspace = $1")
            .bind(workspace)
            .fetch_optional(&mut *tx)
            .await
            .map_err(db_error)?;
    let recorded = recorded.flatten();
    let holds_data: bool = sqlx::query_scalar(
        "select exists (select 1 from rustrag_graph_occurrence where workspace = $1)
             or exists (select 1 from rustrag_graph_relation where workspace = $1)",
    )
    .bind(workspace)
    .fetch_one(&mut *tx)
    .await
    .map_err(db_error)?;
    let store = format!("the graph key {workspace}");
    if crate::store::owner::decide(&store, recorded.as_deref(), owner, fresh, holds_data)?
        == crate::store::owner::Claim::Stamp
    {
        // Version 0 is what `read_version` reports without a row, so the
        // first save still takes the full path and bumps it to 1.
        sqlx::query(
            "insert into rustrag_graph_state (workspace, version, owner) values ($1, 0, $2)
             on conflict (workspace) do update set owner = excluded.owner",
        )
        .bind(workspace)
        .bind(owner)
        .execute(&mut *tx)
        .await
        .map_err(db_error)?;
    }
    tx.commit().await.map_err(db_error)
}

async fn delete(pool: &PgPool, workspace: &str) -> Result<()> {
    let mut tx = pool.begin().await.map_err(db_error)?;
    for table in [
        "rustrag_graph_occurrence",
        "rustrag_graph_relation",
        "rustrag_graph_entity",
        "rustrag_graph_degree",
        "rustrag_graph_state",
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
    tx: &mut Transaction<'_, Postgres>,
    workspace: &str,
    table: &str,
) -> Result<Vec<(Option<String>, u64)>> {
    let statement = format!("select key, ord from {table} where workspace = $1");
    let rows = sqlx::query(&statement)
        .bind(workspace)
        .fetch_all(&mut **tx)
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

/// Delete entity occurrences by key and return their names.
async fn delete_occurrence_keys(
    tx: &mut Transaction<'_, Postgres>,
    workspace: &str,
    keys: &[String],
) -> Result<std::collections::HashSet<String>> {
    let mut names = std::collections::HashSet::new();
    for chunk in keys.chunks(BATCH) {
        let deleted: Vec<String> = sqlx::query_scalar(
            "delete from rustrag_graph_occurrence where workspace = $1 and key = any($2)
             returning name",
        )
        .bind(workspace)
        .bind(chunk.to_vec())
        .fetch_all(&mut **tx)
        .await
        .map_err(db_error)?;
        names.extend(deleted);
    }
    Ok(names)
}

/// Delete relations by key and return the names at their ends.
async fn delete_relation_keys(
    tx: &mut Transaction<'_, Postgres>,
    workspace: &str,
    keys: &[String],
) -> Result<std::collections::HashSet<String>> {
    let mut ends = std::collections::HashSet::new();
    for chunk in keys.chunks(BATCH) {
        let rows = sqlx::query(
            "delete from rustrag_graph_relation where workspace = $1 and key = any($2)
             returning src, tgt",
        )
        .bind(workspace)
        .bind(chunk.to_vec())
        .fetch_all(&mut **tx)
        .await
        .map_err(db_error)?;
        for row in rows {
            ends.insert(row.try_get("src").map_err(db_error)?);
            ends.insert(row.try_get("tgt").map_err(db_error)?);
        }
    }
    Ok(ends)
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
    rows: &[(String, u64, StoredEntity)],
) -> Result<()> {
    for chunk in rows.chunks(BATCH) {
        let row_keys: Vec<String> = chunk.iter().map(|(key, _, _)| key.clone()).collect();
        let ords: Vec<i64> = chunk.iter().map(|(_, ord, _)| *ord as i64).collect();
        let names: Vec<String> = chunk
            .iter()
            .map(|(_, _, entity)| entity.name.clone())
            .collect();
        let documents: Vec<Option<String>> = chunk
            .iter()
            .map(|(_, _, entity)| entity.document_id.clone())
            .collect();
        let types: Vec<String> = chunk
            .iter()
            .map(|(_, _, entity)| entity.entity_type.clone())
            .collect();
        let descriptions: Vec<String> = chunk
            .iter()
            .map(|(_, _, entity)| entity.description.clone())
            .collect();
        let sources: Vec<String> = chunk
            .iter()
            .map(|(_, _, entity)| json_list(&entity.source_ids))
            .collect();
        let paths: Vec<String> = chunk
            .iter()
            .map(|(_, _, entity)| entity.file_path.clone())
            .collect();
        let from: Vec<Option<String>> = chunk
            .iter()
            .map(|(_, _, entity)| entity.window.valid_from.map(|date| date.to_string()))
            .collect();
        let to: Vec<Option<String>> = chunk
            .iter()
            .map(|(_, _, entity)| entity.window.valid_to.map(|date| date.to_string()))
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
    rows: &[(String, u64, StoredRelation)],
) -> Result<()> {
    for chunk in rows.chunks(BATCH) {
        let row_keys: Vec<String> = chunk.iter().map(|(key, _, _)| key.clone()).collect();
        let ords: Vec<i64> = chunk.iter().map(|(_, ord, _)| *ord as i64).collect();
        let srcs: Vec<String> = chunk
            .iter()
            .map(|(_, _, relation)| relation.src.clone())
            .collect();
        let tgts: Vec<String> = chunk
            .iter()
            .map(|(_, _, relation)| relation.tgt.clone())
            .collect();
        let documents: Vec<Option<String>> = chunk
            .iter()
            .map(|(_, _, relation)| relation.document_id.clone())
            .collect();
        let descriptions: Vec<String> = chunk
            .iter()
            .map(|(_, _, relation)| relation.description.clone())
            .collect();
        let keywords: Vec<String> = chunk
            .iter()
            .map(|(_, _, relation)| relation.keywords.clone())
            .collect();
        let weights: Vec<f64> = chunk
            .iter()
            .map(|(_, _, relation)| relation.weight)
            .collect();
        let sources: Vec<String> = chunk
            .iter()
            .map(|(_, _, relation)| json_list(&relation.source_ids))
            .collect();
        let paths: Vec<String> = chunk
            .iter()
            .map(|(_, _, relation)| relation.file_path.clone())
            .collect();
        let from: Vec<Option<String>> = chunk
            .iter()
            .map(|(_, _, relation)| relation.window.valid_from.map(|date| date.to_string()))
            .collect();
        let to: Vec<Option<String>> = chunk
            .iter()
            .map(|(_, _, relation)| relation.window.valid_to.map(|date| date.to_string()))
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
    moves: &[(String, u64)],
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

    fn live_pool() -> Option<(tokio::runtime::Runtime, String)> {
        let Ok(url) = std::env::var("RUSTRAG_TEST_PG_URL") else {
            eprintln!("skipping: set RUSTRAG_TEST_PG_URL to a PostgreSQL URL");
            return None;
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        Some((runtime, url))
    }

    fn edge(src: &str, tgt: &str, document: &str) -> StoredRelation {
        StoredRelation {
            src: src.into(),
            tgt: tgt.into(),
            document_id: Some(document.into()),
            ..StoredRelation::default()
        }
    }

    fn named(name: &str) -> StoredEntity {
        StoredEntity {
            name: name.into(),
            document_id: Some("d0".into()),
            ..StoredEntity::default()
        }
    }

    /// The degree table follows every save, fills itself for a workspace
    /// written before it existed, and serves the overview and the search.
    #[test]
    fn degrees_follow_saves_and_names_are_searched() {
        let Some((runtime, url)) = live_pool() else {
            return;
        };
        runtime.block_on(async {
            let pool = connect(&url).await.unwrap();
            ensure_schema(&pool).await.unwrap();
            let workspace = format!("degree-test-{}", std::process::id());
            let _ = delete(&pool, &workspace).await;
            let day = Date::parse("2024-01-01").unwrap();
            let degree = |pool: PgPool, workspace: String| async move {
                let rows: Vec<(String, i64)> = sqlx::query_as(
                    "select name, degree from rustrag_graph_degree where workspace = $1
                     order by name",
                )
                .bind(workspace)
                .fetch_all(&pool)
                .await
                .unwrap();
                rows
            };

            let mut ended = named("Ёлка_старая");
            ended.window.valid_to = Some(Date::parse("2020-01-01").unwrap());
            let entities = vec![
                named("Сталь 20 листовая"),
                named("20 листовая"),
                named("листовая"),
                named("прокат 20"),
                named("100%_мера"),
                named("hub"),
                // `b` has no entity of its own: a phantom, outside every degree.
                named("a"),
                named("c"),
                ended,
            ];
            let mut relations = vec![
                edge("hub", "a", "d0"),
                edge("a", "hub", "d1"),
                edge("hub", "b", "d0"),
                edge("hub", "hub", "d0"),
                edge("a", "b", "d0"),
            ];
            save(&pool, &workspace, &entities, &relations)
                .await
                .unwrap();
            let expected = |pairs: &[(&str, i64)]| -> Vec<(String, i64)> {
                pairs
                    .iter()
                    .map(|(name, degree)| (name.to_string(), *degree))
                    .collect()
            };
            assert_eq!(
                degree(pool.clone(), workspace.clone()).await,
                expected(&[("a", 1), ("hub", 2)])
            );

            // A save that removes edges recounts only their ends.
            relations.retain(|relation| relation.tgt != "b");
            relations.push(edge("c", "a", "d2"));
            save(&pool, &workspace, &entities, &relations)
                .await
                .unwrap();
            assert_eq!(
                degree(pool.clone(), workspace.clone()).await,
                expected(&[("a", 2), ("c", 1), ("hub", 2)])
            );
            // `b` lost its last edge and has no occurrence.
            let canonical: Vec<String> = sqlx::query_scalar(
                "select name from rustrag_graph_entity where workspace = $1 and name in ('a', 'b')",
            )
            .bind(&workspace)
            .fetch_all(&pool)
            .await
            .unwrap();
            assert_eq!(canonical, ["a"]);

            // A workspace saved by an older release has no degree rows.
            sqlx::query("delete from rustrag_graph_degree where workspace = $1")
                .bind(&workspace)
                .execute(&pool)
                .await
                .unwrap();
            ensure_degrees(&pool, &workspace).await.unwrap();
            assert_eq!(
                degree(pool.clone(), workspace.clone()).await,
                expected(&[("a", 2), ("c", 1), ("hub", 2)])
            );

            // Only names with an occurrence in force are listed: not `b`, a
            // phantom, and not the ended entity.
            assert_eq!(
                top_names(&pool, &workspace, 5, day).await.unwrap(),
                ["a", "hub", "c"]
            );

            let search = |query: &str| {
                let query = crate::store::graph_names::normalize(query);
                let tokens = crate::store::graph_names::search_tokens(&query);
                let pool = pool.clone();
                let workspace = workspace.clone();
                async move {
                    search_names(&pool, &workspace, &query, &tokens, 10, day)
                        .await
                        .unwrap()
                }
            };
            assert_eq!(
                search("20 листовая").await,
                ["20 листовая", "Сталь 20 листовая", "листовая", "прокат 20"]
            );
            // Latin look-alikes fold; LIKE wildcards are literal.
            assert_eq!(search("ПPOKAT").await, ["прокат 20"]);
            assert_eq!(search("100%_").await, ["100%_мера"]);
            // Unescaped, `%0%%` would also match every name with a `0`.
            assert_eq!(search("0%").await, ["100%_мера"]);
            assert!(search("ёлка").await.is_empty());

            let names = labels(&pool, &workspace, day).await.unwrap();
            let mut sorted = names.clone();
            sorted.sort();
            assert_eq!(names, sorted);
            assert_eq!(names.len(), 8);

            delete(&pool, &workspace).await.unwrap();
            assert!(degree(pool.clone(), workspace.clone()).await.is_empty());
        });
    }

    /// A hub with 100k edges: the overview root and one hop stay bounded.
    #[test]
    fn hub_overview_is_bounded() {
        let Some((runtime, url)) = live_pool() else {
            return;
        };
        runtime.block_on(async {
            let pool = connect(&url).await.unwrap();
            ensure_schema(&pool).await.unwrap();
            let workspace = format!("hub-view-test-{}", std::process::id());
            let _ = delete(&pool, &workspace).await;
            let relations: Vec<StoredRelation> = (0..100_000)
                .map(|index| edge("hub", &format!("leaf{index}"), "d0"))
                .collect();
            // An edge to a phantom is not counted: a few leaves are entities,
            // so the hub has a degree, and the rest stay phantoms.
            let mut entities: Vec<StoredEntity> = vec![named("hub")];
            entities.extend((0..5).map(|index| named(&format!("leaf{index}"))));
            save(&pool, &workspace, &entities, &relations)
                .await
                .unwrap();
            let day = Date::parse("2024-01-01").unwrap();

            let started = std::time::Instant::now();
            assert_eq!(top_names(&pool, &workspace, 1, day).await.unwrap(), ["hub"]);
            let root = started.elapsed();
            let started = std::time::Instant::now();
            let hop = load_incident(&pool, &workspace, &["hub".to_string()], Some(day))
                .await
                .unwrap();
            let incident = started.elapsed();
            eprintln!("top_names {root:?}, load_incident {incident:?}");
            assert_eq!(hop.len(), INCIDENT_BUDGET);
            assert!(root < std::time::Duration::from_secs(1), "{root:?}");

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
