//! SQL statements and encoders of the PostgreSQL store.
//!
//! The writer thread ([`super::PgStore`]) owns the runtime and the pool; this
//! module performs one command at a time. Payloads travel as JSON text and are
//! cast to `jsonb` in SQL, so the crate needs no `sqlx` JSON feature; vectors
//! travel as `bytea` arrays.

use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::sync::mpsc::Receiver;
use std::time::Duration;

use serde::de::DeserializeOwned;
use sqlx::postgres::{PgConnection, PgPool, PgPoolOptions, PgRow};
use sqlx::Row;

use super::{redact_secret, redact_url, visible_vector_ids, Command, Loaded, Metadata, Snapshot};
use crate::edition::Date;
use crate::error::{Error, Result};
use crate::ids::md5_hex;
use crate::store::file::{FORMAT, MIN_VERSION, VERSION};
use crate::store::records::{
    AssetRecord, DocStatusRecord, DocumentRecord, LlmCacheEntry, StoredChunk, StoredEntity,
    StoredRelation, VectorKind, VectorRecord, Window,
};
use crate::store::workspace::WorkspaceInfo;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

const DDL: [&str; 40] = [
    "CREATE TABLE IF NOT EXISTS rustrag_workspace (
        workspace TEXT PRIMARY KEY,
        format TEXT NOT NULL,
        version INTEGER NOT NULL,
        pipeline TEXT,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )",
    "CREATE TABLE IF NOT EXISTS rustrag_schema (
        name TEXT PRIMARY KEY,
        applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )",
    "CREATE TABLE IF NOT EXISTS rustrag_documents (
        workspace TEXT NOT NULL,
        ord BIGINT NOT NULL,
        id TEXT NOT NULL,
        payload JSONB NOT NULL,
        PRIMARY KEY (workspace, ord),
        UNIQUE (workspace, id)
    )",
    "CREATE TABLE IF NOT EXISTS rustrag_doc_status (
        workspace TEXT NOT NULL,
        ord BIGINT NOT NULL,
        id TEXT NOT NULL,
        payload JSONB NOT NULL,
        content_hash TEXT,
        PRIMARY KEY (workspace, ord),
        UNIQUE (workspace, id)
    )",
    "CREATE TABLE IF NOT EXISTS rustrag_llm_cache (
        workspace TEXT NOT NULL,
        ord BIGINT NOT NULL,
        key TEXT NOT NULL,
        payload JSONB NOT NULL,
        PRIMARY KEY (workspace, ord),
        UNIQUE (workspace, key)
    )",
    "CREATE TABLE IF NOT EXISTS rustrag_chunks (
        workspace TEXT NOT NULL,
        ord BIGINT NOT NULL,
        id TEXT NOT NULL,
        payload JSONB NOT NULL,
        PRIMARY KEY (workspace, ord),
        UNIQUE (workspace, id)
    )",
    "CREATE TABLE IF NOT EXISTS rustrag_assets (
        workspace TEXT NOT NULL,
        ord BIGINT NOT NULL,
        id TEXT NOT NULL,
        payload JSONB NOT NULL,
        window_start DATE,
        window_end DATE,
        content_hash TEXT,
        PRIMARY KEY (workspace, ord),
        UNIQUE (workspace, id)
    )",
    "CREATE TABLE IF NOT EXISTS rustrag_asset_blobs (
        workspace TEXT NOT NULL,
        id TEXT NOT NULL,
        content_hash TEXT NOT NULL,
        bytes BYTEA NOT NULL,
        PRIMARY KEY (workspace, id)
    )",
    "CREATE TABLE IF NOT EXISTS rustrag_entities (
        workspace TEXT NOT NULL,
        ord BIGINT NOT NULL,
        payload JSONB NOT NULL,
        PRIMARY KEY (workspace, ord)
    )",
    "CREATE TABLE IF NOT EXISTS rustrag_relations (
        workspace TEXT NOT NULL,
        ord BIGINT NOT NULL,
        payload JSONB NOT NULL,
        PRIMARY KEY (workspace, ord)
    )",
    "CREATE TABLE IF NOT EXISTS rustrag_vectors (
        workspace TEXT NOT NULL,
        ord BIGINT NOT NULL,
        kind SMALLINT NOT NULL,
        id TEXT NOT NULL,
        vector BYTEA NOT NULL,
        PRIMARY KEY (workspace, ord)
    )",
    "CREATE INDEX IF NOT EXISTS rustrag_vectors_id ON rustrag_vectors (workspace, id)",
    "ALTER TABLE rustrag_workspace ADD COLUMN IF NOT EXISTS vector_store TEXT",
    "ALTER TABLE rustrag_workspace ADD COLUMN IF NOT EXISTS vector_collection TEXT",
    "ALTER TABLE rustrag_workspace ADD COLUMN IF NOT EXISTS graph_store TEXT",
    "ALTER TABLE rustrag_workspace ADD COLUMN IF NOT EXISTS graph_workspace TEXT",
    "ALTER TABLE rustrag_workspace ADD COLUMN IF NOT EXISTS documents BIGINT",
    "ALTER TABLE rustrag_workspace ADD COLUMN IF NOT EXISTS chunks BIGINT",
    "ALTER TABLE rustrag_workspace ADD COLUMN IF NOT EXISTS entities BIGINT",
    "ALTER TABLE rustrag_workspace ADD COLUMN IF NOT EXISTS relations BIGINT",
    "ALTER TABLE rustrag_workspace ADD COLUMN IF NOT EXISTS vectors BIGINT",
    "ALTER TABLE rustrag_workspace ADD COLUMN IF NOT EXISTS earliest DATE",
    "ALTER TABLE rustrag_workspace ADD COLUMN IF NOT EXISTS latest DATE",
    "ALTER TABLE rustrag_documents ADD COLUMN IF NOT EXISTS window_start DATE",
    "ALTER TABLE rustrag_documents ADD COLUMN IF NOT EXISTS window_end DATE",
    "ALTER TABLE rustrag_chunks ADD COLUMN IF NOT EXISTS window_start DATE",
    "ALTER TABLE rustrag_chunks ADD COLUMN IF NOT EXISTS window_end DATE",
    "ALTER TABLE rustrag_entities ADD COLUMN IF NOT EXISTS window_start DATE",
    "ALTER TABLE rustrag_entities ADD COLUMN IF NOT EXISTS window_end DATE",
    "ALTER TABLE rustrag_relations ADD COLUMN IF NOT EXISTS window_start DATE",
    "ALTER TABLE rustrag_relations ADD COLUMN IF NOT EXISTS window_end DATE",
    "ALTER TABLE rustrag_documents ADD COLUMN IF NOT EXISTS content_hash TEXT",
    "ALTER TABLE rustrag_chunks ADD COLUMN IF NOT EXISTS content_hash TEXT",
    "ALTER TABLE rustrag_entities ADD COLUMN IF NOT EXISTS content_hash TEXT",
    "ALTER TABLE rustrag_relations ADD COLUMN IF NOT EXISTS content_hash TEXT",
    "ALTER TABLE rustrag_vectors ADD COLUMN IF NOT EXISTS content_hash TEXT",
    "CREATE INDEX IF NOT EXISTS rustrag_documents_window \
        ON rustrag_documents (workspace, window_start, window_end)",
    "CREATE INDEX IF NOT EXISTS rustrag_chunks_window \
        ON rustrag_chunks (workspace, window_start, window_end)",
    "CREATE INDEX IF NOT EXISTS rustrag_entities_window \
        ON rustrag_entities (workspace, window_start, window_end)",
    "CREATE INDEX IF NOT EXISTS rustrag_relations_window \
        ON rustrag_relations (workspace, window_start, window_end)",
];

/// Fill the window columns of rows written before they existed.
///
/// The migration is recorded in `rustrag_schema`, so it runs once per database
/// schema. New saves write the columns directly; legacy rows are backfilled from
/// their JSONB payload, with sentinel dates for an open end.
async fn migrate_windows(pool: &PgPool) -> Result<()> {
    let mut transaction = pool.begin().await?;
    let inserted = sqlx::query(
        "INSERT INTO rustrag_schema (name) VALUES ('window_columns')
         ON CONFLICT (name) DO NOTHING RETURNING name",
    )
    .fetch_optional(&mut *transaction)
    .await?;
    if inserted.is_some() {
        for table in [
            "rustrag_documents",
            "rustrag_chunks",
            "rustrag_entities",
            "rustrag_relations",
        ] {
            sqlx::query(&format!(
                "UPDATE {table} SET \
                 window_start = COALESCE((payload->'window'->>'valid_from')::date, \
                                         DATE '0001-01-01'), \
                 window_end = COALESCE((payload->'window'->>'valid_to')::date, \
                                       DATE '9999-12-31') \
                 WHERE window_start IS NULL OR window_end IS NULL"
            ))
            .execute(&mut *transaction)
            .await?;
        }
    }
    transaction.commit().await?;
    Ok(())
}

/// Identity and content state of one stored row.
///
/// `key` is the natural key of the record (id, name, endpoint pair or vector
/// kind/id) paired with its occurrence number, so identical records that are
/// allowed to repeat (graph occurrences) still have a distinct key. `hash` is
/// `None` for rows written before the hash column existed; such a row is
/// treated as changed and rewritten once.
struct RowState<K> {
    key: (K, usize),
    ord: i64,
    hash: Option<String>,
}

/// A row that must move from `old_ord` to its snapshot position.
struct Mover {
    desired: usize,
    old_ord: i64,
    changed: bool,
}

/// The difference between the stored rows and the snapshot.
#[derive(Default)]
struct Diff {
    /// Current `ord` values whose rows disappear.
    deletes: Vec<i64>,
    /// Desired indices of rows that do not exist yet.
    inserts: Vec<usize>,
    /// Desired indices of changed rows that keep their `ord`.
    in_place: Vec<usize>,
    /// Desired indices of rows whose `ord` changes.
    movers: Vec<Mover>,
}

/// Attach an occurrence number to repeated natural keys.
///
/// Records such as entity occurrences may legitimately share a name; the
/// occurrence counter keeps keys unique without inventing a semantic id.
fn occurrence_keys<K: Eq + Hash + Clone>(keys: impl IntoIterator<Item = K>) -> Vec<(K, usize)> {
    let mut counts: HashMap<K, usize> = HashMap::new();
    keys.into_iter()
        .map(|key| {
            let count = counts.entry(key.clone()).or_insert(0);
            let occurrence = *count;
            *count += 1;
            (key, occurrence)
        })
        .collect()
}

/// Plan the minimal writes that turn `current` into `desired`.
///
/// Matching is by natural key (plus occurrence), not by position, so a pure
/// append leaves every existing row alone. A row whose only change is its
/// `ord` is a mover; `apply_payload_plan` parks such rows before moving them,
/// because `ord` is part of the primary key.
fn diff<K: Eq + Hash + Clone>(current: &[RowState<K>], desired: &[RowState<K>]) -> Diff {
    let mut plan = Diff::default();
    let mut by_key: HashMap<(K, usize), (i64, Option<String>)> =
        HashMap::with_capacity(current.len());
    for row in current {
        by_key.insert(row.key.clone(), (row.ord, row.hash.clone()));
    }
    let mut matched_ords: HashSet<i64> = HashSet::with_capacity(desired.len());
    for (desired_index, row) in desired.iter().enumerate() {
        match by_key.get(&row.key) {
            Some((old_ord, old_hash)) => {
                matched_ords.insert(*old_ord);
                let changed = old_hash.as_deref() != row.hash.as_deref();
                if *old_ord == row.ord {
                    if changed {
                        plan.in_place.push(desired_index);
                    }
                } else {
                    plan.movers.push(Mover {
                        desired: desired_index,
                        old_ord: *old_ord,
                        changed,
                    });
                }
            }
            None => plan.inserts.push(desired_index),
        }
    }
    plan.deletes = current
        .iter()
        .filter(|row| !matched_ords.contains(&row.ord))
        .map(|row| row.ord)
        .collect();
    plan
}

/// Build the desired row states from natural keys and measured hashes.
fn desired_states<K: Eq + Hash + Clone>(keys: &[K], hashes: &[String]) -> Vec<RowState<K>> {
    occurrence_keys(keys.iter().cloned())
        .into_iter()
        .zip(hashes.iter().cloned())
        .enumerate()
        .map(|(ord, (key, hash))| RowState {
            key,
            ord: ord as i64,
            hash: Some(hash),
        })
        .collect()
}

/// JSON payload plus its content hash and indexed window bounds.
struct EncodedRows {
    payloads: Vec<String>,
    hashes: Vec<String>,
    starts: Vec<String>,
    ends: Vec<String>,
}

fn encode_rows<T: serde::Serialize>(records: &[T]) -> Result<EncodedRows> {
    let mut payloads = Vec::with_capacity(records.len());
    let mut hashes = Vec::with_capacity(records.len());
    for record in records {
        let payload = serde_json::to_string(record)?;
        hashes.push(md5_hex(payload.as_bytes()));
        payloads.push(payload);
    }
    Ok(EncodedRows {
        payloads,
        hashes,
        starts: Vec::new(),
        ends: Vec::new(),
    })
}

/// Reconcile the blob table with the asset records.
///
/// `blobs` carries only bytes this save still had inline (a fresh asset or a
/// legacy inline one); a record loaded from a previous save already has its row.
/// Unchanged hashes issue no write, and rows whose record disappeared are
/// deleted in the same transaction as the records.
async fn save_asset_blobs(
    connection: &mut PgConnection,
    workspace: &str,
    blobs: &[(String, Vec<u8>)],
    asset_ids: &[String],
) -> Result<()> {
    let rows = sqlx::query("SELECT id, content_hash FROM rustrag_asset_blobs WHERE workspace = $1")
        .bind(workspace)
        .fetch_all(&mut *connection)
        .await?;
    let mut stored = HashMap::with_capacity(rows.len());
    for row in rows {
        stored.insert(
            row.try_get::<String, _>("id")?,
            row.try_get::<String, _>("content_hash")?,
        );
    }
    for (id, bytes) in blobs {
        let hash = md5_hex(bytes);
        if stored.get(id) == Some(&hash) {
            continue;
        }
        sqlx::query(
            "INSERT INTO rustrag_asset_blobs (workspace, id, content_hash, bytes) \
             VALUES ($1, $2, $3, $4) \
             ON CONFLICT (workspace, id) DO UPDATE SET \
                 content_hash = EXCLUDED.content_hash, bytes = EXCLUDED.bytes",
        )
        .bind(workspace)
        .bind(id)
        .bind(&hash)
        .bind(bytes)
        .execute(&mut *connection)
        .await?;
    }
    sqlx::query("DELETE FROM rustrag_asset_blobs WHERE workspace = $1 AND NOT (id = ANY($2))")
        .bind(workspace)
        .bind(asset_ids)
        .execute(&mut *connection)
        .await?;
    Ok(())
}

/// Read a table's `ord`, natural key and stored hash, ordered by insertion.
async fn read_current<K, F>(
    connection: &mut PgConnection,
    query: &str,
    workspace: &str,
    mut key: F,
) -> Result<Vec<RowState<K>>>
where
    K: Eq + Hash + Clone,
    F: FnMut(&PgRow) -> Result<K>,
{
    let rows = sqlx::query(query)
        .bind(workspace)
        .fetch_all(&mut *connection)
        .await?;
    let mut bases = Vec::with_capacity(rows.len());
    let mut ords = Vec::with_capacity(rows.len());
    let mut hashes = Vec::with_capacity(rows.len());
    for row in &rows {
        bases.push(key(row)?);
        ords.push(row.try_get::<i64, _>("ord")?);
        hashes.push(row.try_get::<Option<String>, _>("content_hash")?);
    }
    let keys = occurrence_keys(bases);
    Ok(keys
        .into_iter()
        .zip(ords)
        .zip(hashes)
        .map(|((key, ord), hash)| RowState { key, ord, hash })
        .collect())
}

/// Apply a payload-table plan (documents, chunks, entities, relations).
///
/// `ids` is `Some` for tables with an `id` column. Rows that only move are
/// parked at a negative `ord` first, then unparked; their payloads are not
/// rewritten. New rows and changed payloads are written set-based.
async fn apply_payload_plan(
    connection: &mut PgConnection,
    workspace: &str,
    table: &str,
    plan: &Diff,
    encoded: &EncodedRows,
    ids: Option<&[String]>,
) -> Result<()> {
    if !plan.deletes.is_empty() {
        sqlx::query(&format!(
            "DELETE FROM {table} WHERE workspace = $1 AND ord = ANY($2::bigint[])"
        ))
        .bind(workspace)
        .bind(&plan.deletes)
        .execute(&mut *connection)
        .await?;
    }

    let park: Vec<i64> = plan.movers.iter().map(|mover| mover.old_ord).collect();
    if !park.is_empty() {
        sqlx::query(&format!(
            "UPDATE {table} SET ord = -ord - 1 \
             WHERE workspace = $1 AND ord = ANY($2::bigint[])"
        ))
        .bind(workspace)
        .bind(&park)
        .execute(&mut *connection)
        .await?;
    }

    if !plan.in_place.is_empty() {
        let mut ords = Vec::with_capacity(plan.in_place.len());
        let mut payloads = Vec::with_capacity(plan.in_place.len());
        let mut hashes = Vec::with_capacity(plan.in_place.len());
        let mut starts = Vec::with_capacity(plan.in_place.len());
        let mut ends = Vec::with_capacity(plan.in_place.len());
        for &index in &plan.in_place {
            ords.push(index as i64);
            payloads.push(encoded.payloads[index].clone());
            hashes.push(encoded.hashes[index].clone());
            starts.push(encoded.starts[index].clone());
            ends.push(encoded.ends[index].clone());
        }
        sqlx::query(&format!(
            "UPDATE {table} AS t SET payload = u.payload::jsonb, content_hash = u.hash, \
                 window_start = u.start_date::date, window_end = u.end_date::date \
             FROM unnest($2::bigint[], $3::text[], $4::text[], $5::text[], $6::text[]) \
                 AS u(ord, payload, hash, start_date, end_date) \
             WHERE t.workspace = $1 AND t.ord = u.ord"
        ))
        .bind(workspace)
        .bind(&ords)
        .bind(&payloads)
        .bind(&hashes)
        .bind(&starts)
        .bind(&ends)
        .execute(&mut *connection)
        .await?;
    }

    if !plan.inserts.is_empty() {
        let mut ords = Vec::with_capacity(plan.inserts.len());
        let mut payloads = Vec::with_capacity(plan.inserts.len());
        let mut hashes = Vec::with_capacity(plan.inserts.len());
        let mut starts = Vec::with_capacity(plan.inserts.len());
        let mut ends = Vec::with_capacity(plan.inserts.len());
        let mut insert_ids = Vec::with_capacity(plan.inserts.len());
        for &index in &plan.inserts {
            ords.push(index as i64);
            payloads.push(encoded.payloads[index].clone());
            hashes.push(encoded.hashes[index].clone());
            starts.push(encoded.starts[index].clone());
            ends.push(encoded.ends[index].clone());
            if let Some(ids) = ids {
                insert_ids.push(ids[index].clone());
            }
        }
        if ids.is_some() {
            sqlx::query(&format!(
                "INSERT INTO {table} \
                     (workspace, ord, id, payload, window_start, window_end, content_hash) \
                 SELECT $1, u.ord, u.id, u.payload::jsonb, u.start_date::date, \
                        u.end_date::date, u.hash \
                 FROM unnest($2::bigint[], $3::text[], $4::text[], $5::text[], $6::text[], \
                             $7::text[]) AS u(ord, id, payload, start_date, end_date, hash)"
            ))
            .bind(workspace)
            .bind(&ords)
            .bind(&insert_ids)
            .bind(&payloads)
            .bind(&starts)
            .bind(&ends)
            .bind(&hashes)
            .execute(&mut *connection)
            .await?;
        } else {
            sqlx::query(&format!(
                "INSERT INTO {table} \
                     (workspace, ord, payload, window_start, window_end, content_hash) \
                 SELECT $1, u.ord, u.payload::jsonb, u.start_date::date, u.end_date::date, u.hash \
                 FROM unnest($2::bigint[], $3::text[], $4::text[], $5::text[], $6::text[]) \
                     AS u(ord, payload, start_date, end_date, hash)"
            ))
            .bind(workspace)
            .bind(&ords)
            .bind(&payloads)
            .bind(&starts)
            .bind(&ends)
            .bind(&hashes)
            .execute(&mut *connection)
            .await?;
        }
    }

    let pure: Vec<&Mover> = plan.movers.iter().filter(|mover| !mover.changed).collect();
    if !pure.is_empty() {
        let mut old_ords = Vec::with_capacity(pure.len());
        let mut new_ords = Vec::with_capacity(pure.len());
        for mover in pure {
            old_ords.push(mover.old_ord);
            new_ords.push(mover.desired as i64);
        }
        sqlx::query(&format!(
            "UPDATE {table} AS t SET ord = u.new_ord \
             FROM unnest($2::bigint[], $3::bigint[]) AS u(old_ord, new_ord) \
             WHERE t.workspace = $1 AND t.ord = -(u.old_ord + 1)"
        ))
        .bind(workspace)
        .bind(&old_ords)
        .bind(&new_ords)
        .execute(&mut *connection)
        .await?;
    }

    let changed: Vec<&Mover> = plan.movers.iter().filter(|mover| mover.changed).collect();
    if !changed.is_empty() {
        let mut old_ords = Vec::with_capacity(changed.len());
        let mut new_ords = Vec::with_capacity(changed.len());
        let mut payloads = Vec::with_capacity(changed.len());
        let mut hashes = Vec::with_capacity(changed.len());
        let mut starts = Vec::with_capacity(changed.len());
        let mut ends = Vec::with_capacity(changed.len());
        for mover in changed {
            old_ords.push(mover.old_ord);
            new_ords.push(mover.desired as i64);
            payloads.push(encoded.payloads[mover.desired].clone());
            hashes.push(encoded.hashes[mover.desired].clone());
            starts.push(encoded.starts[mover.desired].clone());
            ends.push(encoded.ends[mover.desired].clone());
        }
        sqlx::query(&format!(
            "UPDATE {table} AS t SET ord = u.new_ord, payload = u.payload::jsonb, \
                 content_hash = u.hash, window_start = u.start_date::date, \
                 window_end = u.end_date::date \
             FROM unnest($2::bigint[], $3::bigint[], $4::text[], $5::text[], $6::text[], $7::text[]) \
                 AS u(old_ord, new_ord, payload, hash, start_date, end_date) \
             WHERE t.workspace = $1 AND t.ord = -(u.old_ord + 1)"
        ))
        .bind(workspace)
        .bind(&old_ords)
        .bind(&new_ords)
        .bind(&payloads)
        .bind(&hashes)
        .bind(&starts)
        .bind(&ends)
        .execute(&mut *connection)
        .await?;
    }
    Ok(())
}

/// Apply a document-status plan.
///
/// Statuses have no validity window, so they use a narrower statement than
/// [`apply_payload_plan`]; the park-then-move scheme is the same, because `ord`
/// is part of the primary key.
async fn apply_status_plan(
    connection: &mut PgConnection,
    workspace: &str,
    plan: &Diff,
    encoded: &EncodedRows,
    ids: &[String],
) -> Result<()> {
    if !plan.deletes.is_empty() {
        sqlx::query(
            "DELETE FROM rustrag_doc_status WHERE workspace = $1 AND ord = ANY($2::bigint[])",
        )
        .bind(workspace)
        .bind(&plan.deletes)
        .execute(&mut *connection)
        .await?;
    }

    let park: Vec<i64> = plan.movers.iter().map(|mover| mover.old_ord).collect();
    if !park.is_empty() {
        sqlx::query(
            "UPDATE rustrag_doc_status SET ord = -ord - 1 \
             WHERE workspace = $1 AND ord = ANY($2::bigint[])",
        )
        .bind(workspace)
        .bind(&park)
        .execute(&mut *connection)
        .await?;
    }

    if !plan.in_place.is_empty() {
        let mut ords = Vec::with_capacity(plan.in_place.len());
        let mut payloads = Vec::with_capacity(plan.in_place.len());
        let mut hashes = Vec::with_capacity(plan.in_place.len());
        for &index in &plan.in_place {
            ords.push(index as i64);
            payloads.push(encoded.payloads[index].clone());
            hashes.push(encoded.hashes[index].clone());
        }
        sqlx::query(
            "UPDATE rustrag_doc_status AS t SET payload = u.payload::jsonb, content_hash = u.hash \
             FROM unnest($2::bigint[], $3::text[], $4::text[]) AS u(ord, payload, hash) \
             WHERE t.workspace = $1 AND t.ord = u.ord",
        )
        .bind(workspace)
        .bind(&ords)
        .bind(&payloads)
        .bind(&hashes)
        .execute(&mut *connection)
        .await?;
    }

    if !plan.inserts.is_empty() {
        let mut ords = Vec::with_capacity(plan.inserts.len());
        let mut insert_ids = Vec::with_capacity(plan.inserts.len());
        let mut payloads = Vec::with_capacity(plan.inserts.len());
        let mut hashes = Vec::with_capacity(plan.inserts.len());
        for &index in &plan.inserts {
            ords.push(index as i64);
            insert_ids.push(ids[index].clone());
            payloads.push(encoded.payloads[index].clone());
            hashes.push(encoded.hashes[index].clone());
        }
        sqlx::query(
            "INSERT INTO rustrag_doc_status (workspace, ord, id, payload, content_hash) \
             SELECT $1, u.ord, u.id, u.payload::jsonb, u.hash \
             FROM unnest($2::bigint[], $3::text[], $4::text[], $5::text[]) \
                 AS u(ord, id, payload, hash)",
        )
        .bind(workspace)
        .bind(&ords)
        .bind(&insert_ids)
        .bind(&payloads)
        .bind(&hashes)
        .execute(&mut *connection)
        .await?;
    }

    let pure: Vec<&Mover> = plan.movers.iter().filter(|mover| !mover.changed).collect();
    if !pure.is_empty() {
        let mut old_ords = Vec::with_capacity(pure.len());
        let mut new_ords = Vec::with_capacity(pure.len());
        for mover in pure {
            old_ords.push(mover.old_ord);
            new_ords.push(mover.desired as i64);
        }
        sqlx::query(
            "UPDATE rustrag_doc_status AS t SET ord = u.new_ord \
             FROM unnest($2::bigint[], $3::bigint[]) AS u(old_ord, new_ord) \
             WHERE t.workspace = $1 AND t.ord = -(u.old_ord + 1)",
        )
        .bind(workspace)
        .bind(&old_ords)
        .bind(&new_ords)
        .execute(&mut *connection)
        .await?;
    }

    let changed: Vec<&Mover> = plan.movers.iter().filter(|mover| mover.changed).collect();
    if !changed.is_empty() {
        let mut old_ords = Vec::with_capacity(changed.len());
        let mut new_ords = Vec::with_capacity(changed.len());
        let mut payloads = Vec::with_capacity(changed.len());
        let mut hashes = Vec::with_capacity(changed.len());
        for mover in changed {
            old_ords.push(mover.old_ord);
            new_ords.push(mover.desired as i64);
            payloads.push(encoded.payloads[mover.desired].clone());
            hashes.push(encoded.hashes[mover.desired].clone());
        }
        sqlx::query(
            "UPDATE rustrag_doc_status AS t SET ord = u.new_ord, payload = u.payload::jsonb, \
                 content_hash = u.hash \
             FROM unnest($2::bigint[], $3::bigint[], $4::text[], $5::text[]) \
                 AS u(old_ord, new_ord, payload, hash) \
             WHERE t.workspace = $1 AND t.ord = -(u.old_ord + 1)",
        )
        .bind(workspace)
        .bind(&old_ords)
        .bind(&new_ords)
        .bind(&payloads)
        .bind(&hashes)
        .execute(&mut *connection)
        .await?;
    }
    Ok(())
}

/// Replace the status rows of one workspace in one transaction.
async fn save_statuses(pool: &PgPool, workspace: &str, statuses: &[DocStatusRecord]) -> Result<()> {
    let encoded = encode_rows(statuses)?;
    let ids = statuses
        .iter()
        .map(|status| status.id.clone())
        .collect::<Vec<_>>();
    let mut transaction = pool.begin().await?;
    let connection = &mut *transaction;
    let current = read_current(
        connection,
        "SELECT ord, id, content_hash FROM rustrag_doc_status \
         WHERE workspace = $1 ORDER BY ord",
        workspace,
        |row| Ok(row.try_get::<String, _>("id")?),
    )
    .await?;
    let plan = diff(&current, &desired_states(&ids, &encoded.hashes));
    apply_status_plan(connection, workspace, &plan, &encoded, &ids).await?;
    transaction.commit().await?;
    Ok(())
}

/// Replace the LLM cache rows of one workspace in one transaction.
///
/// Cache rows are bounded (5000) and rewritten on their own schedule, so a full
/// replace keeps the statement simple without touching the record tables.
async fn save_llm_cache(pool: &PgPool, workspace: &str, entries: &[LlmCacheEntry]) -> Result<()> {
    let encoded = encode_rows(entries)?;
    let keys = entries
        .iter()
        .map(|entry| entry.key.clone())
        .collect::<Vec<_>>();
    let ords: Vec<i64> = (0..entries.len() as i64).collect();
    let mut transaction = pool.begin().await?;
    sqlx::query("DELETE FROM rustrag_llm_cache WHERE workspace = $1")
        .bind(workspace)
        .execute(&mut *transaction)
        .await?;
    if !entries.is_empty() {
        sqlx::query(
            "INSERT INTO rustrag_llm_cache (workspace, ord, key, payload) \
             SELECT $1, u.ord, u.key, u.payload::jsonb \
             FROM unnest($2::bigint[], $3::text[], $4::text[]) AS u(ord, key, payload)",
        )
        .bind(workspace)
        .bind(&ords)
        .bind(&keys)
        .bind(&encoded.payloads)
        .execute(&mut *transaction)
        .await?;
    }
    transaction.commit().await?;
    Ok(())
}

/// Apply a vector-table plan.
///
/// Vectors use `bytea` little-endian `f32` and the `kind`/`id` natural key; the
/// same park-then-move scheme keeps `ord` stable without rewriting unchanged
/// embeddings.
async fn apply_vector_plan(
    connection: &mut PgConnection,
    workspace: &str,
    plan: &Diff,
    kinds: &[i16],
    ids: &[String],
    vectors: &[Vec<u8>],
    hashes: &[String],
) -> Result<()> {
    if !plan.deletes.is_empty() {
        sqlx::query("DELETE FROM rustrag_vectors WHERE workspace = $1 AND ord = ANY($2::bigint[])")
            .bind(workspace)
            .bind(&plan.deletes)
            .execute(&mut *connection)
            .await?;
    }

    let park: Vec<i64> = plan.movers.iter().map(|mover| mover.old_ord).collect();
    if !park.is_empty() {
        sqlx::query(
            "UPDATE rustrag_vectors SET ord = -ord - 1 \
             WHERE workspace = $1 AND ord = ANY($2::bigint[])",
        )
        .bind(workspace)
        .bind(&park)
        .execute(&mut *connection)
        .await?;
    }

    if !plan.in_place.is_empty() {
        let mut update_ords = Vec::with_capacity(plan.in_place.len());
        let mut update_bytes = Vec::with_capacity(plan.in_place.len());
        let mut update_hashes = Vec::with_capacity(plan.in_place.len());
        for &index in &plan.in_place {
            update_ords.push(index as i64);
            update_bytes.push(vectors[index].clone());
            update_hashes.push(hashes[index].clone());
        }
        sqlx::query(
            "UPDATE rustrag_vectors AS t SET vector = u.vector, content_hash = u.hash \
             FROM unnest($2::bigint[], $3::bytea[], $4::text[]) AS u(ord, vector, hash) \
             WHERE t.workspace = $1 AND t.ord = u.ord",
        )
        .bind(workspace)
        .bind(&update_ords)
        .bind(&update_bytes)
        .bind(&update_hashes)
        .execute(&mut *connection)
        .await?;
    }

    if !plan.inserts.is_empty() {
        let mut insert_ords = Vec::with_capacity(plan.inserts.len());
        let mut insert_kinds = Vec::with_capacity(plan.inserts.len());
        let mut insert_ids = Vec::with_capacity(plan.inserts.len());
        let mut insert_bytes = Vec::with_capacity(plan.inserts.len());
        let mut insert_hashes = Vec::with_capacity(plan.inserts.len());
        for &index in &plan.inserts {
            insert_ords.push(index as i64);
            insert_kinds.push(kinds[index]);
            insert_ids.push(ids[index].clone());
            insert_bytes.push(vectors[index].clone());
            insert_hashes.push(hashes[index].clone());
        }
        sqlx::query(
            "INSERT INTO rustrag_vectors (workspace, ord, kind, id, vector, content_hash) \
             SELECT $1, u.ord, u.kind, u.id, u.vector, u.hash \
             FROM unnest($2::bigint[], $3::smallint[], $4::text[], $5::bytea[], $6::text[]) \
                 AS u(ord, kind, id, vector, hash)",
        )
        .bind(workspace)
        .bind(&insert_ords)
        .bind(&insert_kinds)
        .bind(&insert_ids)
        .bind(&insert_bytes)
        .bind(&insert_hashes)
        .execute(&mut *connection)
        .await?;
    }

    let pure: Vec<&Mover> = plan.movers.iter().filter(|mover| !mover.changed).collect();
    if !pure.is_empty() {
        let mut old_ords = Vec::with_capacity(pure.len());
        let mut new_ords = Vec::with_capacity(pure.len());
        for mover in pure {
            old_ords.push(mover.old_ord);
            new_ords.push(mover.desired as i64);
        }
        sqlx::query(
            "UPDATE rustrag_vectors AS t SET ord = u.new_ord \
             FROM unnest($2::bigint[], $3::bigint[]) AS u(old_ord, new_ord) \
             WHERE t.workspace = $1 AND t.ord = -(u.old_ord + 1)",
        )
        .bind(workspace)
        .bind(&old_ords)
        .bind(&new_ords)
        .execute(&mut *connection)
        .await?;
    }

    let changed: Vec<&Mover> = plan.movers.iter().filter(|mover| mover.changed).collect();
    if !changed.is_empty() {
        let mut old_ords = Vec::with_capacity(changed.len());
        let mut new_ords = Vec::with_capacity(changed.len());
        let mut moved_bytes = Vec::with_capacity(changed.len());
        let mut moved_hashes = Vec::with_capacity(changed.len());
        for mover in changed {
            old_ords.push(mover.old_ord);
            new_ords.push(mover.desired as i64);
            moved_bytes.push(vectors[mover.desired].clone());
            moved_hashes.push(hashes[mover.desired].clone());
        }
        sqlx::query(
            "UPDATE rustrag_vectors AS t SET ord = u.new_ord, vector = u.vector, \
                 content_hash = u.hash \
             FROM unnest($2::bigint[], $3::bigint[], $4::bytea[], $5::text[]) \
                 AS u(old_ord, new_ord, vector, hash) \
             WHERE t.workspace = $1 AND t.ord = -(u.old_ord + 1)",
        )
        .bind(workspace)
        .bind(&old_ords)
        .bind(&new_ords)
        .bind(&moved_bytes)
        .bind(&moved_hashes)
        .execute(&mut *connection)
        .await?;
    }
    Ok(())
}

struct Worker {
    url: String,
    workspace: String,
    pool: Option<PgPool>,
    ready: bool,
}

impl Worker {
    async fn ensure(&mut self) -> Result<()> {
        if self.pool.is_none() {
            let pool = PgPoolOptions::new()
                .max_connections(2)
                .acquire_timeout(CONNECT_TIMEOUT)
                .connect(&self.url)
                .await
                .map_err(|error| {
                    let message = format!(
                        "cannot connect to PostgreSQL at {}: {error}",
                        redact_url(&self.url)
                    );
                    Error::Message(redact_secret(&message, &self.url))
                })?;
            self.pool = Some(pool);
        }
        if !self.ready {
            let pool = self.pool.as_ref().expect("pool just connected");
            for statement in DDL {
                sqlx::query(statement)
                    .execute(pool)
                    .await
                    .map_err(|error| {
                        Error::Message(format!("cannot create the rustrag schema: {error}"))
                    })?;
            }
            migrate_windows(pool).await?;
            self.ready = true;
        }
        Ok(())
    }

    async fn init(&mut self) -> Result<()> {
        self.ensure().await?;
        sqlx::query(
            "INSERT INTO rustrag_workspace
                 (workspace, format, version, pipeline, documents, chunks, entities, relations, vectors)
             VALUES ($1, $2, $3, NULL, 0, 0, 0, 0, 0)
             ON CONFLICT (workspace) DO UPDATE SET format = EXCLUDED.format,
                 version = EXCLUDED.version",
        )
        .bind(&self.workspace)
        .bind(FORMAT)
        .bind(VERSION as i32)
        .execute(self.pool.as_ref().expect("pool after ensure"))
        .await?;
        Ok(())
    }

    async fn metadata(&mut self) -> Result<Option<Metadata>> {
        self.ensure().await?;
        let pool = self.pool.as_ref().expect("pool after ensure");
        let meta = sqlx::query(
            "SELECT format, version, pipeline, vector_store, vector_collection,
                    graph_store, graph_workspace,
                    documents, chunks, entities, relations, vectors,
                    earliest::text AS earliest, latest::text AS latest,
                    updated_at::text AS updated_at
             FROM rustrag_workspace WHERE workspace = $1",
        )
        .bind(&self.workspace)
        .fetch_optional(pool)
        .await?;
        let Some(meta) = meta else {
            return Ok(None);
        };
        let format: String = meta.try_get("format")?;
        if format != FORMAT {
            return Err(Error::Message(format!(
                "unsupported workspace format: {format}"
            )));
        }
        let version: i32 = meta.try_get("version")?;
        if version < MIN_VERSION as i32 || version > VERSION as i32 {
            return Err(Error::Message(format!(
                "unsupported workspace version {version} (expected {MIN_VERSION}..={VERSION})"
            )));
        }
        let pipeline = match meta.try_get::<Option<String>, _>("pipeline")? {
            Some(text) => Some(serde_json::from_str(&text)?),
            None => None,
        };
        let info = metadata_info(&meta)?;
        Ok(Some(Metadata {
            pipeline,
            vector_store: meta.try_get::<Option<String>, _>("vector_store")?,
            vector_collection: meta.try_get::<Option<String>, _>("vector_collection")?,
            graph_store: meta.try_get::<Option<String>, _>("graph_store")?,
            graph_workspace: meta.try_get::<Option<String>, _>("graph_workspace")?,
            stamp: meta.try_get::<String, _>("updated_at")?,
            info,
        }))
    }

    async fn load(&mut self) -> Result<Option<Loaded>> {
        let Some(meta) = self.metadata().await? else {
            return Ok(None);
        };
        let pool = self.pool.as_ref().expect("pool after metadata").clone();
        let documents =
            read_payloads::<DocumentRecord>(&pool, "rustrag_documents", &self.workspace).await?;
        let doc_status =
            read_payloads::<DocStatusRecord>(&pool, "rustrag_doc_status", &self.workspace).await?;
        let llm_cache =
            read_payloads::<LlmCacheEntry>(&pool, "rustrag_llm_cache", &self.workspace).await?;
        let chunks = read_payloads::<StoredChunk>(&pool, "rustrag_chunks", &self.workspace).await?;
        let entities =
            read_payloads::<StoredEntity>(&pool, "rustrag_entities", &self.workspace).await?;
        let relations =
            read_payloads::<StoredRelation>(&pool, "rustrag_relations", &self.workspace).await?;
        // A workspace whose vectors live in Qdrant keeps none here.
        let vectors = if meta.vector_store.is_some() {
            Vec::new()
        } else {
            read_vectors(&pool, &self.workspace).await?
        };
        let assets = read_payloads::<AssetRecord>(&pool, "rustrag_assets", &self.workspace).await?;
        Ok(Some(Loaded {
            pipeline: meta.pipeline,
            vector_store: meta.vector_store,
            vector_collection: meta.vector_collection,
            graph_store: meta.graph_store,
            graph_workspace: meta.graph_workspace,
            documents,
            doc_status,
            llm_cache,
            chunks,
            entities,
            relations,
            vectors,
            assets,
        }))
    }

    async fn load_visible(&mut self, as_of: Date) -> Result<Option<Loaded>> {
        let Some(meta) = self.metadata().await? else {
            return Ok(None);
        };
        let pool = self.pool.as_ref().expect("pool after metadata").clone();
        let date = as_of.to_string();
        let documents = read_payloads_visible::<DocumentRecord>(
            &pool,
            "rustrag_documents",
            &self.workspace,
            &date,
        )
        .await?;
        let chunks =
            read_payloads_visible::<StoredChunk>(&pool, "rustrag_chunks", &self.workspace, &date)
                .await?;
        let entities = read_payloads_visible::<StoredEntity>(
            &pool,
            "rustrag_entities",
            &self.workspace,
            &date,
        )
        .await?;
        let relations = read_payloads_visible::<StoredRelation>(
            &pool,
            "rustrag_relations",
            &self.workspace,
            &date,
        )
        .await?;
        // Qdrant holds the vectors of such a workspace and the caller reads
        // them by key; sending every visible id here would be wasted.
        let vectors = if meta.vector_store.is_some() {
            Vec::new()
        } else {
            let ids = visible_vector_ids(&chunks, &entities, &relations);
            read_vectors_visible(&pool, &self.workspace, &ids).await?
        };
        // Assets are content-addressed and not windowed: a date-filtered view
        // still needs them to serve an image from any visible document.
        let assets = read_payloads::<AssetRecord>(&pool, "rustrag_assets", &self.workspace).await?;
        Ok(Some(Loaded {
            pipeline: meta.pipeline,
            vector_store: meta.vector_store,
            vector_collection: meta.vector_collection,
            graph_store: meta.graph_store,
            graph_workspace: meta.graph_workspace,
            documents,
            doc_status: Vec::new(),
            llm_cache: Vec::new(),
            chunks,
            entities,
            relations,
            vectors,
            assets,
        }))
    }

    /// Bytes of one blob-backed asset, or `None` when the row is missing.
    async fn asset_bytes(&mut self, id: &str) -> Result<Option<Vec<u8>>> {
        self.ensure().await?;
        let row =
            sqlx::query("SELECT bytes FROM rustrag_asset_blobs WHERE workspace = $1 AND id = $2")
                .bind(&self.workspace)
                .bind(id)
                .fetch_optional(self.pool.as_ref().expect("pool after ensure"))
                .await?;
        match row {
            Some(row) => Ok(Some(row.try_get::<Vec<u8>, _>("bytes")?)),
            None => Ok(None),
        }
    }

    async fn save_statuses(&mut self, statuses: &[DocStatusRecord]) -> Result<()> {
        self.ensure().await?;
        let pool = self.pool.as_ref().expect("pool after ensure");
        save_statuses(pool, &self.workspace, statuses).await
    }

    async fn save_llm_cache(&mut self, entries: &[LlmCacheEntry]) -> Result<()> {
        self.ensure().await?;
        let pool = self.pool.as_ref().expect("pool after ensure");
        save_llm_cache(pool, &self.workspace, entries).await
    }

    async fn save(&mut self, snapshot: &Snapshot) -> Result<()> {
        self.ensure().await?;
        let pool = self.pool.as_ref().expect("pool after ensure").clone();
        let workspace = self.workspace.clone();
        let pipeline = match &snapshot.pipeline {
            Some(config) => Some(serde_json::to_string(config)?),
            None => None,
        };
        let mut documents = encode_rows(&snapshot.documents)?;
        (documents.starts, documents.ends) =
            encode_windows(&snapshot.documents, |record| record.window);
        let document_ids = snapshot
            .documents
            .iter()
            .map(|document| document.id.clone())
            .collect::<Vec<_>>();
        let mut chunks = encode_rows(&snapshot.chunks)?;
        (chunks.starts, chunks.ends) = encode_windows(&snapshot.chunks, |record| record.window);
        let chunk_ids = snapshot
            .chunks
            .iter()
            .map(|chunk| chunk.id.clone())
            .collect::<Vec<_>>();
        let mut entities = encode_rows(&snapshot.entities)?;
        (entities.starts, entities.ends) =
            encode_windows(&snapshot.entities, |record| record.window);
        let entity_keys = snapshot
            .entities
            .iter()
            .map(|entity| entity.name.clone())
            .collect::<Vec<_>>();
        let mut relations = encode_rows(&snapshot.relations)?;
        (relations.starts, relations.ends) =
            encode_windows(&snapshot.relations, |record| record.window);
        let relation_keys = snapshot
            .relations
            .iter()
            .map(|relation| (relation.src.clone(), relation.tgt.clone()))
            .collect::<Vec<_>>();
        let (vector_kinds, vector_ids, vector_bytes, vector_hashes) =
            encode_vectors(&snapshot.vectors);
        let info = snapshot.info();
        let earliest = info.earliest.map(|date| date.to_string());
        let latest = info.latest.map(|date| date.to_string());
        let mut transaction = pool.begin().await?;
        let connection = &mut *transaction;
        sqlx::query(
            "INSERT INTO rustrag_workspace
                 (workspace, format, version, pipeline, vector_store, vector_collection,
                  graph_store, graph_workspace,
                  documents, chunks, entities, relations, vectors, earliest, latest)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14::date, $15::date)
             ON CONFLICT (workspace) DO UPDATE SET format = EXCLUDED.format,
                 version = EXCLUDED.version, pipeline = EXCLUDED.pipeline,
                 vector_store = EXCLUDED.vector_store,
                 vector_collection = EXCLUDED.vector_collection,
                 graph_store = EXCLUDED.graph_store,
                 graph_workspace = EXCLUDED.graph_workspace,
                 documents = EXCLUDED.documents,
                 chunks = EXCLUDED.chunks,
                 entities = EXCLUDED.entities,
                 relations = EXCLUDED.relations,
                 vectors = EXCLUDED.vectors,
                 earliest = EXCLUDED.earliest,
                 latest = EXCLUDED.latest,
                 updated_at = now()",
        )
        .bind(&workspace)
        .bind(FORMAT)
        .bind(VERSION as i32)
        .bind(&pipeline)
        .bind(&snapshot.vector_store)
        .bind(&snapshot.vector_collection)
        .bind(&snapshot.graph_store)
        .bind(&snapshot.graph_workspace)
        .bind(info.documents as i64)
        .bind(info.chunks as i64)
        .bind(info.entities as i64)
        .bind(info.relations as i64)
        .bind(info.vectors as i64)
        .bind(&earliest)
        .bind(&latest)
        .execute(&mut *connection)
        .await?;

        // Documents and chunks are identified by their stable id.
        let current = read_current(
            connection,
            "SELECT ord, id, content_hash FROM rustrag_documents \
             WHERE workspace = $1 ORDER BY ord",
            &workspace,
            |row| Ok(row.try_get::<String, _>("id")?),
        )
        .await?;
        let plan = diff(&current, &desired_states(&document_ids, &documents.hashes));
        apply_payload_plan(
            connection,
            &workspace,
            "rustrag_documents",
            &plan,
            &documents,
            Some(&document_ids),
        )
        .await?;

        let status = encode_rows(&snapshot.doc_status)?;
        let status_ids = snapshot
            .doc_status
            .iter()
            .map(|record| record.id.clone())
            .collect::<Vec<_>>();
        let current = read_current(
            connection,
            "SELECT ord, id, content_hash FROM rustrag_doc_status \
             WHERE workspace = $1 ORDER BY ord",
            &workspace,
            |row| Ok(row.try_get::<String, _>("id")?),
        )
        .await?;
        let plan = diff(&current, &desired_states(&status_ids, &status.hashes));
        apply_status_plan(connection, &workspace, &plan, &status, &status_ids).await?;

        let current = read_current(
            connection,
            "SELECT ord, id, content_hash FROM rustrag_chunks WHERE workspace = $1 ORDER BY ord",
            &workspace,
            |row| Ok(row.try_get::<String, _>("id")?),
        )
        .await?;
        let plan = diff(&current, &desired_states(&chunk_ids, &chunks.hashes));
        apply_payload_plan(
            connection,
            &workspace,
            "rustrag_chunks",
            &plan,
            &chunks,
            Some(&chunk_ids),
        )
        .await?;

        let mut assets = encode_rows(&snapshot.assets)?;
        // Assets are content-addressed and not edition-windowed; the sentinel
        // range keeps the shared insert/update planner happy.
        assets.starts = vec!["0001-01-01".to_string(); snapshot.assets.len()];
        assets.ends = vec!["9999-12-31".to_string(); snapshot.assets.len()];
        let asset_ids = snapshot
            .assets
            .iter()
            .map(|asset| asset.id.clone())
            .collect::<Vec<_>>();
        let current = read_current(
            connection,
            "SELECT ord, id, content_hash FROM rustrag_assets WHERE workspace = $1 ORDER BY ord",
            &workspace,
            |row| Ok(row.try_get::<String, _>("id")?),
        )
        .await?;
        let plan = diff(&current, &desired_states(&asset_ids, &assets.hashes));
        apply_payload_plan(
            connection,
            &workspace,
            "rustrag_assets",
            &plan,
            &assets,
            Some(&asset_ids),
        )
        .await?;
        save_asset_blobs(connection, &workspace, &snapshot.blobs, &asset_ids).await?;

        // A Neo4j workspace keeps its graph elsewhere: the record tables hold
        // no graph rows, exactly as the full rewrite did.
        if snapshot.graph_store.is_none() {
            let current = read_current(
                connection,
                "SELECT ord, COALESCE(payload->>'name', '') AS name, content_hash \
                 FROM rustrag_entities WHERE workspace = $1 ORDER BY ord",
                &workspace,
                |row| Ok(row.try_get::<String, _>("name")?),
            )
            .await?;
            let plan = diff(&current, &desired_states(&entity_keys, &entities.hashes));
            apply_payload_plan(
                connection,
                &workspace,
                "rustrag_entities",
                &plan,
                &entities,
                None,
            )
            .await?;

            let current = read_current(
                connection,
                "SELECT ord, COALESCE(payload->>'src', '') AS src, \
                        COALESCE(payload->>'tgt', '') AS tgt, content_hash \
                 FROM rustrag_relations WHERE workspace = $1 ORDER BY ord",
                &workspace,
                |row| {
                    Ok((
                        row.try_get::<String, _>("src")?,
                        row.try_get::<String, _>("tgt")?,
                    ))
                },
            )
            .await?;
            let plan = diff(&current, &desired_states(&relation_keys, &relations.hashes));
            apply_payload_plan(
                connection,
                &workspace,
                "rustrag_relations",
                &plan,
                &relations,
                None,
            )
            .await?;
        } else {
            for table in ["rustrag_entities", "rustrag_relations"] {
                sqlx::query(&format!("DELETE FROM {table} WHERE workspace = $1"))
                    .bind(&workspace)
                    .execute(&mut *connection)
                    .await?;
            }
        }

        if snapshot.vector_store.is_none() {
            let current = read_current(
                connection,
                "SELECT ord, kind, id, content_hash FROM rustrag_vectors \
                 WHERE workspace = $1 ORDER BY ord",
                &workspace,
                |row| {
                    Ok((
                        row.try_get::<i16, _>("kind")?,
                        row.try_get::<String, _>("id")?,
                    ))
                },
            )
            .await?;
            let keys = vector_kinds
                .iter()
                .copied()
                .zip(vector_ids.iter().cloned())
                .collect::<Vec<_>>();
            let plan = diff(&current, &desired_states(&keys, &vector_hashes));
            apply_vector_plan(
                connection,
                &workspace,
                &plan,
                &vector_kinds,
                &vector_ids,
                &vector_bytes,
                &vector_hashes,
            )
            .await?;
        } else {
            sqlx::query("DELETE FROM rustrag_vectors WHERE workspace = $1")
                .bind(&workspace)
                .execute(&mut *connection)
                .await?;
        }

        transaction.commit().await?;
        Ok(())
    }

    async fn names(&mut self) -> Result<Vec<String>> {
        self.ensure().await?;
        let rows = sqlx::query("SELECT workspace FROM rustrag_workspace ORDER BY workspace")
            .fetch_all(self.pool.as_ref().expect("pool after ensure"))
            .await?;
        let mut names = Vec::with_capacity(rows.len());
        for row in rows {
            names.push(row.try_get::<String, _>("workspace")?);
        }
        Ok(names)
    }

    async fn delete(&mut self) -> Result<bool> {
        self.ensure().await?;
        let pool = self.pool.as_ref().expect("pool after ensure").clone();
        let mut transaction = pool.begin().await?;
        let removed: bool = sqlx::query_scalar(
            "SELECT EXISTS (SELECT 1 FROM rustrag_workspace WHERE workspace = $1)",
        )
        .bind(&self.workspace)
        .fetch_one(&mut *transaction)
        .await?;
        if removed {
            for table in [
                "rustrag_documents",
                "rustrag_doc_status",
                "rustrag_llm_cache",
                "rustrag_chunks",
                "rustrag_entities",
                "rustrag_relations",
                "rustrag_vectors",
                "rustrag_assets",
                "rustrag_asset_blobs",
                "rustrag_workspace",
            ] {
                sqlx::query(&format!("DELETE FROM {table} WHERE workspace = $1"))
                    .bind(&self.workspace)
                    .execute(&mut *transaction)
                    .await?;
            }
        }
        transaction.commit().await?;
        Ok(removed)
    }
}

pub(super) fn worker(url: String, workspace: String, rx: Receiver<Command>) {
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            let message = format!("cannot start the PostgreSQL runtime: {error}");
            while let Ok(command) = rx.recv() {
                reject(command, &message);
            }
            return;
        }
    };
    let mut worker = Worker {
        url,
        workspace,
        pool: None,
        ready: false,
    };
    while let Ok(command) = rx.recv() {
        match command {
            Command::Shutdown => break,
            Command::Init(reply) => {
                let _ = reply.send(runtime.block_on(worker.init()));
            }
            Command::Load(reply) => {
                let _ = reply.send(runtime.block_on(worker.load()));
            }
            Command::LoadVisible(as_of, reply) => {
                let _ = reply.send(runtime.block_on(worker.load_visible(as_of)));
            }
            Command::Metadata(reply) => {
                let _ = reply.send(runtime.block_on(worker.metadata()));
            }
            Command::Save(snapshot, reply) => {
                let _ = reply.send(runtime.block_on(worker.save(&snapshot)));
            }
            Command::SaveStatuses(statuses, reply) => {
                let _ = reply.send(runtime.block_on(worker.save_statuses(&statuses)));
            }
            Command::SaveLlmCache(entries, reply) => {
                let _ = reply.send(runtime.block_on(worker.save_llm_cache(&entries)));
            }
            Command::Names(reply) => {
                let _ = reply.send(runtime.block_on(worker.names()));
            }
            Command::Delete(reply) => {
                let _ = reply.send(runtime.block_on(worker.delete()));
            }
            Command::AssetBytes(id, reply) => {
                let _ = reply.send(runtime.block_on(worker.asset_bytes(&id)));
            }
        }
    }
}

fn reject(command: Command, message: &str) {
    let error = || Error::Message(message.to_string());
    match command {
        Command::Init(reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Load(reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::LoadVisible(_, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Metadata(reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Save(_, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::SaveStatuses(_, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::SaveLlmCache(_, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Names(reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Delete(reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::AssetBytes(_, reply) => {
            let _ = reply.send(Err(error()));
        }
        Command::Shutdown => {}
    }
}

/// Read the summary counters, or `None` for a row saved before they existed.
fn metadata_info(row: &PgRow) -> Result<Option<WorkspaceInfo>> {
    let documents = row.try_get::<Option<i64>, _>("documents")?;
    let chunks = row.try_get::<Option<i64>, _>("chunks")?;
    let entities = row.try_get::<Option<i64>, _>("entities")?;
    let relations = row.try_get::<Option<i64>, _>("relations")?;
    let vectors = row.try_get::<Option<i64>, _>("vectors")?;
    let (Some(documents), Some(chunks), Some(entities), Some(relations), Some(vectors)) =
        (documents, chunks, entities, relations, vectors)
    else {
        return Ok(None);
    };
    let earliest = row
        .try_get::<Option<String>, _>("earliest")?
        .and_then(|value| Date::parse(&value).ok());
    let latest = row
        .try_get::<Option<String>, _>("latest")?
        .and_then(|value| Date::parse(&value).ok());
    let count = |value: i64| usize::try_from(value).unwrap_or(0);
    Ok(Some(WorkspaceInfo {
        documents: count(documents),
        chunks: count(chunks),
        entities: count(entities),
        relations: count(relations),
        vectors: count(vectors),
        earliest,
        latest,
    }))
}

async fn read_payloads<T: DeserializeOwned>(
    pool: &PgPool,
    table: &str,
    workspace: &str,
) -> Result<Vec<T>> {
    let rows = sqlx::query(&format!(
        "SELECT payload::text AS payload FROM {table} WHERE workspace = $1 ORDER BY ord"
    ))
    .bind(workspace)
    .fetch_all(pool)
    .await?;
    decode_payloads(rows, table)
}

/// Read payloads whose stored window contains `as_of`.
///
/// `window_start`/`window_end` are indexed columns (`0001-01-01` and
/// `9999-12-31` stand in for unbounded ends), so the filter reaches only the
/// rows in force instead of scanning every edition's JSONB.
async fn read_payloads_visible<T: DeserializeOwned>(
    pool: &PgPool,
    table: &str,
    workspace: &str,
    as_of: &str,
) -> Result<Vec<T>> {
    let rows = sqlx::query(&format!(
        "SELECT payload::text AS payload FROM {table} WHERE workspace = $1 \
         AND window_start <= $2::date AND window_end > $2::date \
         ORDER BY ord"
    ))
    .bind(workspace)
    .bind(as_of)
    .fetch_all(pool)
    .await?;
    decode_payloads(rows, table)
}

fn decode_payloads<T: DeserializeOwned>(rows: Vec<PgRow>, table: &str) -> Result<Vec<T>> {
    let mut out = Vec::with_capacity(rows.len());
    for (index, row) in rows.into_iter().enumerate() {
        let text: String = row.try_get("payload")?;
        out.push(serde_json::from_str(&text).map_err(|error| {
            Error::Message(format!("{table}[{index}]: invalid payload: {error}"))
        })?);
    }
    Ok(out)
}

async fn read_vectors(pool: &PgPool, workspace: &str) -> Result<Vec<VectorRecord>> {
    let rows = sqlx::query(
        "SELECT kind, id, vector FROM rustrag_vectors WHERE workspace = $1 ORDER BY ord",
    )
    .bind(workspace)
    .fetch_all(pool)
    .await?;
    decode_vectors(rows)
}

async fn read_vectors_visible(
    pool: &PgPool,
    workspace: &str,
    ids: &std::collections::HashSet<String>,
) -> Result<Vec<VectorRecord>> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let ids: Vec<String> = ids.iter().cloned().collect();
    let rows = sqlx::query(
        "SELECT kind, id, vector FROM rustrag_vectors \
         WHERE workspace = $1 AND id = ANY($2::text[]) ORDER BY ord",
    )
    .bind(workspace)
    .bind(ids)
    .fetch_all(pool)
    .await?;
    decode_vectors(rows)
}

fn decode_vectors(rows: Vec<PgRow>) -> Result<Vec<VectorRecord>> {
    let mut out = Vec::with_capacity(rows.len());
    for (index, row) in rows.into_iter().enumerate() {
        let kind: i16 = row.try_get("kind")?;
        let kind = match kind {
            0 => VectorKind::Entity,
            1 => VectorKind::Relation,
            2 => VectorKind::Chunk,
            other => {
                return Err(Error::Message(format!(
                    "rustrag_vectors[{index}]: unknown vector kind {other}"
                )))
            }
        };
        let id: String = row.try_get("id")?;
        let bytes: Vec<u8> = row.try_get("vector")?;
        out.push(VectorRecord {
            kind,
            id,
            vector: decode_vector(&bytes)
                .map_err(|error| Error::Message(format!("rustrag_vectors[{index}]: {error}")))?,
        });
    }
    Ok(out)
}

/// Window bounds for the indexed columns; open ends use sentinels so the
/// predicate is a plain range comparison.
fn encode_windows<T>(records: &[T], window: impl Fn(&T) -> Window) -> (Vec<String>, Vec<String>) {
    let mut starts = Vec::with_capacity(records.len());
    let mut ends = Vec::with_capacity(records.len());
    for record in records {
        let window = window(record);
        starts.push(
            window
                .valid_from
                .map_or_else(|| "0001-01-01".to_string(), |date| date.to_string()),
        );
        ends.push(
            window
                .valid_to
                .map_or_else(|| "9999-12-31".to_string(), |date| date.to_string()),
        );
    }
    (starts, ends)
}

fn encode_vectors(records: &[VectorRecord]) -> (Vec<i16>, Vec<String>, Vec<Vec<u8>>, Vec<String>) {
    let mut kinds = Vec::with_capacity(records.len());
    let mut ids = Vec::with_capacity(records.len());
    let mut vectors = Vec::with_capacity(records.len());
    let mut hashes = Vec::with_capacity(records.len());
    for record in records {
        kinds.push(match record.kind {
            VectorKind::Entity => 0,
            VectorKind::Relation => 1,
            VectorKind::Chunk => 2,
        });
        ids.push(record.id.clone());
        let mut bytes = Vec::with_capacity(record.vector.len() * 4);
        for value in &record.vector {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        hashes.push(md5_hex(&bytes));
        vectors.push(bytes);
    }
    (kinds, ids, vectors, hashes)
}

fn decode_vector(bytes: &[u8]) -> std::result::Result<Vec<f32>, String> {
    if bytes.len() % 4 != 0 {
        return Err(format!(
            "vector byte length {} is not a multiple of four",
            bytes.len()
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_bytes_round_trip() {
        let original = vec![1.5_f32, -0.25, 0.0, f32::MAX];
        let (kinds, ids, bytes, hashes) = encode_vectors(&[VectorRecord {
            kind: VectorKind::Chunk,
            id: "chunk-1".into(),
            vector: original.clone(),
        }]);
        assert_eq!(kinds, vec![2]);
        assert_eq!(ids, vec!["chunk-1".to_string()]);
        assert_eq!(decode_vector(&bytes[0]).unwrap(), original);
        assert_eq!(hashes[0], md5_hex(&bytes[0]));
    }

    #[test]
    fn rejects_a_truncated_vector() {
        assert!(decode_vector(&[0, 0, 0]).is_err());
    }

    fn row(key: &str, ord: i64, hash: &str) -> RowState<String> {
        RowState {
            key: (key.to_string(), 0),
            ord,
            hash: Some(hash.to_string()),
        }
    }

    /// Apply a plan to a list of rows, emulating the SQL park/move steps.
    fn simulate(
        current: &[RowState<String>],
        desired: &[RowState<String>],
        plan: &Diff,
    ) -> Vec<(i64, (String, usize), String)> {
        let mut rows: Vec<(i64, (String, usize), String)> = current
            .iter()
            .map(|row| {
                (
                    row.ord,
                    row.key.clone(),
                    row.hash.clone().unwrap_or_default(),
                )
            })
            .collect();
        rows.retain(|(ord, _, _)| !plan.deletes.contains(ord));
        for &index in &plan.in_place {
            let key = desired[index].key.clone();
            for row in rows.iter_mut().filter(|row| row.1 == key) {
                row.2 = desired[index].hash.clone().unwrap();
            }
        }
        // Movers are parked first so that swapping two positions cannot make a
        // later match hit a row that already moved.
        for row in rows.iter_mut() {
            if plan.movers.iter().any(|mover| mover.old_ord == row.0) {
                row.0 = -row.0 - 1;
            }
        }
        for mover in &plan.movers {
            let target = &desired[mover.desired];
            let parked = -mover.old_ord - 1;
            for row in rows.iter_mut().filter(|row| row.0 == parked) {
                row.0 = mover.desired as i64;
                row.1 = target.key.clone();
                row.2 = target.hash.clone().unwrap();
            }
        }
        for &index in &plan.inserts {
            let target = &desired[index];
            rows.push((
                index as i64,
                target.key.clone(),
                target.hash.clone().unwrap(),
            ));
        }
        rows.sort_by_key(|row| row.0);
        rows
    }

    #[test]
    fn diff_keeps_an_unchanged_table_untouched() {
        let current = vec![row("a", 0, "1"), row("b", 1, "2"), row("c", 2, "3")];
        let desired = vec![row("a", 0, "1"), row("b", 1, "2"), row("c", 2, "3")];
        let plan = diff(&current, &desired);
        assert!(plan.deletes.is_empty());
        assert!(plan.inserts.is_empty());
        assert!(plan.in_place.is_empty());
        assert!(plan.movers.is_empty());
    }

    #[test]
    fn diff_classifies_insert_update_and_delete_by_natural_key() {
        let current = vec![row("a", 0, "1"), row("b", 1, "2"), row("c", 2, "3")];
        let desired = vec![row("a", 0, "1"), row("b", 1, "9"), row("d", 2, "4")];
        let plan = diff(&current, &desired);
        assert_eq!(plan.deletes, vec![2]);
        assert_eq!(plan.in_place, vec![1]);
        assert_eq!(plan.inserts, vec![2]);
        assert!(plan.movers.is_empty());
        let expected: Vec<_> = desired
            .iter()
            .map(|row| (row.ord, row.key.clone(), row.hash.clone().unwrap()))
            .collect();
        assert_eq!(simulate(&current, &desired, &plan), expected);
    }

    #[test]
    fn diff_moves_rows_when_the_sequence_order_changes() {
        let current = vec![row("a", 0, "1"), row("b", 1, "2"), row("c", 2, "3")];
        let desired = vec![
            row("a", 0, "1"),
            row("x", 1, "4"),
            row("b", 2, "2"),
            row("c", 3, "3"),
        ];
        let plan = diff(&current, &desired);
        assert_eq!(plan.inserts, vec![1]);
        let mut moved: Vec<(i64, i64)> = plan
            .movers
            .iter()
            .map(|mover| (mover.old_ord, mover.desired as i64))
            .collect();
        moved.sort_unstable();
        assert_eq!(moved, vec![(1, 2), (2, 3)]);
        assert!(plan.movers.iter().all(|mover| !mover.changed));
        let expected: Vec<_> = desired
            .iter()
            .map(|row| (row.ord, row.key.clone(), row.hash.clone().unwrap()))
            .collect();
        assert_eq!(simulate(&current, &desired, &plan), expected);
    }

    #[test]
    fn diff_uses_occurrence_for_repeated_graph_keys() {
        let current = vec![
            RowState {
                key: ("Арендатор".to_string(), 0),
                ord: 0,
                hash: Some("old".into()),
            },
            RowState {
                key: ("Арендатор".to_string(), 1),
                ord: 1,
                hash: Some("old".into()),
            },
        ];
        let desired = vec![
            RowState {
                key: ("Арендатор".to_string(), 0),
                ord: 0,
                hash: Some("old".into()),
            },
            RowState {
                key: ("Арендатор".to_string(), 1),
                ord: 1,
                hash: Some("new".into()),
            },
        ];
        let plan = diff(&current, &desired);
        assert_eq!(plan.in_place, vec![1]);
        assert!(plan.deletes.is_empty());
        assert!(plan.inserts.is_empty());
    }

    #[test]
    fn diff_rewrites_rows_written_before_the_hash_column() {
        let current = vec![RowState {
            key: ("a".to_string(), 0),
            ord: 0,
            hash: None,
        }];
        let desired = vec![row("a", 0, "1")];
        let plan = diff(&current, &desired);
        assert_eq!(plan.in_place, vec![0]);
    }

    #[test]
    fn payload_hash_survives_a_round_trip() {
        let chunk = StoredChunk {
            id: "chunk-1".into(),
            document_id: "doc-1".into(),
            content: "Должник обязан возместить убытки.".into(),
            file_path: "doc.txt".into(),
            window: Window {
                valid_from: Some(Date::parse("2020-01-01").unwrap()),
                valid_to: Some(Date::parse("2022-01-01").unwrap()),
            },
            shared: true,
            document_ids: vec!["doc-1".into(), "doc-2".into()],
            terms: vec!["должник".into(), "убыток".into()],
            keywords: vec!["договор".into()],
            content_headings: Some("Договор → Раздел 1".into()),
        };
        let first = encode_rows(std::slice::from_ref(&chunk)).unwrap();
        let decoded: StoredChunk = serde_json::from_str(&first.payloads[0]).unwrap();
        let second = encode_rows(std::slice::from_ref(&decoded)).unwrap();
        assert_eq!(first.hashes, second.hashes);
        assert_eq!(first.payloads, second.payloads);
    }
}
