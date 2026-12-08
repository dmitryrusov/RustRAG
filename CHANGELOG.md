# Changelog

All notable changes to RustRAG are documented here.

## Unreleased

### Web interface

- The Documents and Knowledge graph screens read the workspace chosen in the page. The choice was
  sent only with `fetch`, and those screens use `XMLHttpRequest`, so they showed the default
  workspace (empty).
- The Knowledge graph screen no longer stays empty after a visit to an empty workspace. The
  application clears the label it shows when a graph comes back empty and keeps that in the browser,
  so the screen never asked for a graph again, even for a workspace with data. Every page load now
  starts from the whole graph.
- The workspace selector no longer overlaps the version of the application in narrow windows. Its
  place is measured from the header instead of being a fixed offset from the middle of the page: it
  sits in the gap between the tabs and the version, shrinks to the gap, or moves under the header
  on the right when the window is too narrow for either.

### Answers

- A question whose context does not fit the model's window is cut to fit instead of failing with
  `exceeds the available context size`. The window of one request comes from
  `RUSTRAG_LLM_CONTEXT_TOKENS` or, for a llama.cpp server, from `/props`; the prompt is counted with
  the server's `/tokenize` and `max_total_tokens` is narrowed until the prompt and the answer fit
  (without `/tokenize`, by RustRAG's own, larger, count). Ranking is not changed; `/query` reports
  `context_fit` when it cut. `/query/data` is not cut. New setting `llm.context_tokens`.

### Administration

- The administration page has a tab "Настройки индексирования" with a start and pause button for
  the indexing service (the corpus driver, which runs in its own container). It shows the phase,
  the shard and document in work, the saved chunks with a progress bar, the speed and the time
  left. A pause takes effect after the batch in flight is saved, so nothing is lost; the choice is
  kept in `<data dir>/.rustrag/indexing/control.json` and survives a restart, and without it the
  service runs. The service reports in `status.json` next to it. `GET` and `PUT /admin/indexing`
  (admin only) read and set the same thing.

### External stores

- A Qdrant collection and a PostgreSQL graph key belong to one workspace. Both are named after the
  workspace, so two workspaces with the same name (the same directory name under another root, or a
  renamed workspace whose old name was reused) wrote into one store, and the second save deleted the
  first one's points and rows. A file workspace now has a random `workspace_id` in `meta.json`; its
  first save records the id in the collection metadata and in `rustrag_graph_state.owner`. A save
  by another workspace stops with an error before anything is written. A store without an owner
  record, written by an earlier release, is taken over only by a workspace that already names it in
  `meta.json`; a workspace that has never saved to it must find it empty. `RUSTRAG_ADOPT_STORES=1`
  replaces a stale record. Neo4j and PostgreSQL record stores keep no owner record.
- The PostgreSQL graph creates its tables under an advisory lock. Two processes creating them on an
  empty database failed on a duplicate catalog row, and the store that failed hung when it was
  dropped. A store whose connection fails now stops cleanly on drop (the same for Qdrant).

### Server settings

- The `Сервер` tab of the admin page holds every setting the server reads from its
  arguments and environment (87 of them in 12 sections: LLM, judge, embeddings, reranker,
  vision model, PDF parser, Qdrant, graph store, indexing and queue, server, authentication,
  LDAP), built from one table so a new setting appears on the page. A value saved there is
  kept in `.rustrag/server.json` and wins over the argument and the variable at the next
  start; the page says which saved values wait for a restart and has a **Restart** button
  that works under a supervisor (`RUSTRAG_RESTART_SUPERVISED=1`). Values are checked on save
  (type, range, pairs, cross-field rules, files, LDAP rules) and a section can test the real
  connection with the values on the form: LLM (with the slots of a llama.cpp server), embeddings
  (dimension), reranker, Qdrant, PostgreSQL, the directory. Secrets are write-only and a
  password in an address is shown as `***`. `RUSTRAG_IGNORE_STORED_SETTINGS=1` starts the
  server without the stored values.
- New variables, so that these were settable at all: `RUSTRAG_INDEX_STRATEGY`, `_SIZE`,
  `_OVERLAP`, `_PROFILE`, `_CASCADE` (the chunking of documents the server indexes) and
  `RUSTRAG_LOGIN_ATTEMPTS`, `RUSTRAG_LOGIN_REFILL_SECS`.

### Workspace rules

- The workspace rules of a directory account can come from its LDAP groups
  (`RUSTRAG_LDAP_GROUP_RULES_FILE` or `RUSTRAG_LDAP_GROUP_RULES`): every listed group of
  the person adds its rules, rules for one pattern are merged flag by flag, and the result
  replaces the stored rules at each sign-in, so a change of membership applies at the next
  one. `*` as the group is everybody; a rule without flags closes what no group opens.
  The admin page then shows the rules of directory accounts read-only. The file is
  checked at start.

- An account can carry rules per workspace with the flags create, read, update and
  delete (`access` on `/admin/users`, the **права** editor on the admin page): a name,
  a prefix ending in `*` or `*`, the most specific rule winning, a rule without flags
  hiding a workspace. An account with rules is held to them on every request
  (the compatibility endpoints by `RUSTRAG-WORKSPACE`, the scoped API by the path);
  `GET /workspaces` lists only what it may read. An account without rules keeps the
  access of its role, admins are not restricted. Changes apply at once and survive
  directory sign-ins.

### Sign-in

- `GET /login` is a sign-in page of the server (name and password, or the API token
  with an empty name): it says why a sign-in failed (wrong password, too many attempts
  with the wait, directory unavailable), mentions the directory when LDAP is on, and
  takes the person back to the page they came from. The application's own welcome and
  sign-in screens (`#/welcome`, `#/login`) lead to it; with authentication off it opens
  the page as a guest at once.
- The admin-page link and the workspace selector that the server adds to the pages sit in
  one bar in the middle of the header; they used to lie over the version and the
  repository button.
- People can sign in with an LDAP or Active Directory account (`RUSTRAG_LDAP_*`, see
  the README). The server finds the person, binds as that person with the typed
  password, and takes the role from the groups (`RUSTRAG_LDAP_ADMIN_GROUPS`,
  `RUSTRAG_LDAP_VIEWER_GROUPS`; `memberOf` and a group search). The account appears
  on the admin page marked `ldap` and can be disabled or deleted there; its
  password is never stored, and the admin page does not change it. A local account
  is never handed to the directory. An empty password is refused before any
  request, every filter value is escaped, a wrong password answers 401 and an
  unreachable directory 503. `ldap://`, StartTLS and `ldaps://` are supported;
  `/auth-status` reports `ldap_enabled`.
- `deploy/ldap` and the `ldap` compose profile start a test OpenLDAP with the
  `memberOf` overlay, a read-only service account and a CA of its own, plus a
  second RustRAG signed in through it. `init.ps1` makes random passwords; none is
  in git. The compose `rustrag` service passes the `RUSTRAG_LDAP_*` variables
  through (empty URL: off).

### Web page

- Both pages show the RustRAG logo instead of the bolt of the project this one
  was modelled on, and `/webui/` no longer prints that project's name beside the
  title. Every remaining `lightrag` in the bundled pages is renamed: the browser
  storage keys (`RUSTRAG-API-TOKEN`, ...), the page config (`window.__RUSTRAG_CONFIG__`),
  the console tags and the link of the repository button, which now points to
  RustRAG. A test checks that no page of the bundle names the other product.
  A browser that still holds the old keys has them renamed once, before the page
  reads them (the injected script `migrateLegacyKeys`): the session and the saved
  settings carry over and no old key stays in `localStorage` or `sessionStorage`.

## 0.66.0 - 2026-12-05

### Shutdown

- `serve` stops on SIGTERM and Ctrl+C. It stops accepting connections, waits for
  running requests and the document being indexed (at most
  `RUSTRAG_SHUTDOWN_TIMEOUT_SECS`, 30 by default) and exits with code 0. The
  documents still queued are marked `failed` with a message that points to
  `/documents/reprocess_failed`, and new documents are refused while stopping.
  As PID 1 in a container the server used to ignore SIGTERM and was killed with
  code 137 after the grace period.
- A document status created for a failure no longer loses its error message.

### Build

- `[profile.fast]` (no LTO, 16 codegen units) and `--build-arg PROFILE=fast` for
  `deploy/Dockerfile.reindex`: an image of the current source builds in about two
  minutes instead of six. The default stays `release` (fat LTO). The `dev` profile
  keeps line tables only, which shortens the test build.

### Deployment

- The llama.cpp context in the compose file is 32768 tokens (8192 per slot,
  was 4096): indexing prompts reach about 6000 tokens plus up to 2048 of answer.
  `deploy/smoke-reindex.ps1` indexes three chunks into a test workspace and
  scans the llama log for context overflow. `rustrag`, `rustrag-reindex` and
  `rustrag-graph` get `stop_grace_period: 45s`.
- The OpenAI bridge requires `BRIDGE_API_KEY` and refuses to start without it.
  `/v1/models` requires the key; the key is compared in constant time; the body is
  limited to `MAX_BODY_BYTES` (1 MiB).
- Compose publishes the RustRAG, bridge, reindex and graph ports on `127.0.0.1`
  only. Qdrant is pinned to `v1.20.2`.
- The Dockerfile fails when `RUSTRAG_DEB_SHA256` is empty; the checksum is always
  verified.
- `deploy/compose.source.yml` builds the `rustrag` service from the current
  source (`deploy/Dockerfile.reindex`, image `rustrag:source`, profile from
  `RUSTRAG_PROFILE`). The default `rustrag` image installs the release `.deb` and
  has none of the changes after the tag; the compose file and the deploy README
  say so.

### Editions

- Editions added out of order no longer overlap. `close_editions` closes an
  edition at the nearest later start of its work and moves back an end it set
  earlier: adding 2010, 2020 and then 2015 leaves 2010 valid until 2015, not
  2020, so a query on 2016 sees only the 2015 edition. Chunks, entities and
  relations of the document follow. A declared end (`declared_to`) is kept.
- Editions with equal starts still do not close each other, but all of them now
  close at the next later edition (`close_editions` and `resolve_windows`);
  before, only the last one did and the others stayed visible forever.

### Retrieval (`--vector-ann`)

- The candidate search runs once per point kind (chunk, entity, relation) instead
  of once over the whole collection. In one search the chunks crowded out the
  other kinds: for a real query 1018 of the 1024 nearest points were chunks,
  so the query got 3 entities where the exact path returned 40. On the gost
  workspace the overlap with the exact path is now 38-40 of 40 entities.
- The Qdrant payload carries the validity window of the record behind each point
  (`valid_from`/`valid_to`, packed `YYYYMMDD`, open ends as `0`/`99999999`; for
  an entity or relation the envelope of its occurrences), and the candidate
  search filters by `as_of` in Qdrant. Before, the window was applied after the
  search: for a past date the nearest points were later editions, and on the
  gost workspace `as_of=2000-01-01` left 0-23 of 40 entities. Now 398 of 400
  entities over ten queries match the exact path for 2000 and 399 of 400 for
  2008. A save writes the window; a window that alone changed (a later edition
  closed it) is a payload update without the vector, one request per distinct
  window. Points written before have no window and are filtered locally as
  before; `rustrag workspace sync-windows` writes the windows of an existing
  collection from the payloads alone (gost: 165 821 points in 208 s).
- A save creates the missing payload indexes `kind`, `rustrag`, `valid_from`
  and `valid_to` (besides `id`).
- The candidate search asks Qdrant for `hnsw_ef` = twice the limit. With the
  default beam a kind-filtered search returned 33 of the exact top 64 entities
  for one gost query; with it 64 of 64, at the same latency.
- The incident edges are read only for the `top_k` entities the local branch
  selects among the candidates, ranked as that branch ranks them: by the degree
  of the other end, then by the merged weight. Before, every candidate got its
  heaviest edges by weight, and a hub's best-connected edges of low weight were
  missing (on gost for 2008, 24 of the exact top 40 relations for one query).
  Every row of a kept pair is read, so the merged relation has all its
  documents' chunks. Entities are read for the candidates and the ends of
  relation candidates, not for the far ends of every incident edge.
- A date-filtered candidate search enables ACORN in Qdrant. The filtered HNSW
  walk lost visible points behind excluded ones; a wider beam did not help.
  On gost for 2008 the exact top 40 found among the candidates rose from 226 to
  234 of 240 entities and from 210 to 239 of 240 chunks.
- PostgreSQL: the endpoint indexes are `(workspace, src, tgt)` and
  `(workspace, tgt, src)` with `weight`, `ord` and the window included; they
  replace `(workspace, src)` and `(workspace, tgt)` and are built on the first
  connection (seconds on gost, longer on a large graph; writes wait). Degrees
  and pairs are read without heap fetches, and a pair no longer scans every
  edge of its source. Distinct neighbours are counted in byte order.
- On gost (10 queries × 3 dates against the exact path): top-40 relations
  0.964 → 0.996, top-20 chunks 0.902 → 0.978, worst query 0.60 → 0.95 and
  0.50 → 0.70; median ANN query 1.66 s → 0.80 s.
- The Qdrant and Neo4j clients no longer keep idle connections. The client
  thread drives its runtime only inside a command, and Qdrant closes idle
  connections after about 5 seconds, so the first query after a pause failed
  with "error sending request".

- A hub entity no longer pulls its whole neighbourhood into a query. Each
  entity gets a share of 10 000 edges divided over the entities (at least 16
  each), instead of the 10 000 oldest edges of the whole list (ranked as
  described above; `load_incident`, now used by the graph view only, keeps
  the heaviest by weight); `load_names` returns at
  most 1000 occurrences per name. Node degrees of the slice come from the
  database (distinct neighbours, same date filter), so the ranking by degree
  matches the full graph instead of counting only the edges in the slice.
- Merged descriptions of entities and relations are bounded to 8 KiB (whole
  pieces are appended, the rest is dropped), so one hub cannot exceed
  `max_entity_tokens` on its own and empty the entity list. Source ids merge
  through a set: a hub with thousands of occurrences no longer costs a
  quadratic scan. This applies to the exact snapshot as well.
- ANN candidates are cut to the limit by similarity, not by insertion order.
  Qdrant scores are kept; a point found by several query vectors (`low`,
  `high`, `query`) keeps its best score; candidates are sorted best first
  (ties by `ord`) and the limit then keeps the closest visible points of each
  kind. Before, the merged list was sorted by `ord` and truncated, so the
  oldest points survived and the closest were dropped. The kept set is still
  laid out in `ord` order, like the exact snapshot.
- A relation that Qdrant returns as a candidate now reaches the global branch
  even when neither endpoint is an entity candidate: the relation rows are read
  by endpoint pair and both endpoints are loaded. Before, such candidates only
  fetched a vector that no graph relation could match.
- KG-related chunks are chosen by the retrieval rules, not by chunk id. The
  entity and relation selection runs first; then, for `pick=vector`, Qdrant
  returns the exact top chunks of the related union by similarity (enough to
  cover the VECTOR quota), and the chunk index is partial, so the pick ranks
  those vectors instead of silently falling back to weighted polling. For
  `pick=weight` no vector is fetched; the selected chunk texts come from the
  workspace records. The previous code kept the 512 lexicographically smallest
  related ids, which dropped most chunks of a hub entity.
- `Workspace::ann_snapshot` takes the `RetrievalOptions` and `RetrievalQuery`
  of the query instead of a list of vectors.
- A relation vector is matched to its relation whatever direction the first
  stored record has (vectors use the sorted pair). This also applies to the
  exact snapshot.

### Server

- `--vector-ann` queries no longer open the workspace per request. A file
  registry serves `/workspaces/{name}/query` (every date and `all_dates`),
  the compatible `/query` and `/api/chat` from the cached workspace handle; a
  PostgreSQL registry caches one ANN view per date and one for `all_dates`.
  Before, each compatible query and each `all_dates` query re-read
  `chunks.jsonl`, rebuilt BM25 and started new Qdrant/PostgreSQL workers.
- Workspace handles and cached views are opened on the blocking pool, and
  concurrent first requests share one open. Two simultaneous first requests
  used to open the workspace twice and keep only one of the handles.
- `--vector-ann` queries run on the blocking pool: the candidate search, the
  graph rows by key and the vectors by id are blocking Qdrant/PostgreSQL
  round trips and no longer occupy an async worker.
- `POST /workspaces/{name}/close` also drops the cached ANN views.
- `WorkspaceRegistry::opened` counts workspace opens.
- A save by another process is noticed. The cached workspace handle, views and
  snapshots lived until the restart, so after `rustrag-reindex` added a document
  the query server found its entities but not its chunks. The server compares a
  save stamp (`generation` in `meta.json`; for PostgreSQL the time of the last
  save) at most every two seconds per workspace (`AppState::with_cache_ttl`) and
  drops every cache of the workspace when it moved. `POST .../close` now drops
  the retrieval snapshots too. A save by the server itself is not a change.
- A query-only server (`--vector-ann` with a vector store) refuses every route
  that changes documents, records or the graph with 409 before the handler
  runs. They used to change the in-memory state and fail on `save` with 500, so
  the server reported state that was not on disk and left `pending` rows behind.
  `WorkspaceRegistry::query_only` tells the two cases apart.

### Security

- With a token, a user JWT is checked against the user list on every request:
  a disabled or deleted user gets 401 at once instead of keeping access for the
  eight hours of the token, and a `viewer` may only read and query. A viewer
  could delete documents, edit the graph and upload.
- Without a token `PUT /settings` and `/admin/users` answer 403. Anyone who
  could reach the port was the admin and could, for example, create a user.
- CORS is off by default (`RUSTRAG_CORS_ORIGINS` lists allowed origins, `*` the
  old behaviour), and a request that changes something with an `Origin` of
  another site is refused with 403. A page on any site could post to a server
  on `127.0.0.1`.
- An anonymous `/health` shows no directories and no provider addresses, and a
  provider URL never shows credentials or a query string. `GET /settings` lists
  users and file paths for admins only.
- `/auth/verify` reports the caller's own name and role; it always answered
  `admin`. A JSON login with an empty `password` and the token in `api_key` is
  accepted; the empty field used to hide the next one.
- `users.json` and `settings.json` move to `<data dir>/.rustrag/` on the first
  start, where a scan of the input directory never looks.
- An empty `RUSTRAG_API_TOKEN` falls back to `RUSTRAG_API_TOKEN_FILE`; the
  compose file passes both, and the OpenAI bridge sends the token to RustRAG.

- `POST /documents/reprocess_failed` read any file the server could open: the
  path came from the `file_source` of a text request or an upload name, so
  `{"file_source": "/data/workspaces/users.json"}` followed by a retry put the
  file's first characters into the document list. A failed document is retried
  only from a relative path under the input directory that a scan would index
  too (no hidden, skipped or workspace directory), and a path that leaves the
  directory after symlinks are resolved is refused.
- A scan of the input directory skips the server's own `users.json` and
  `settings.json`.

### Storage

- A file save flushes every record file, the generation directory and
  `meta.json` to disk before and after the commit. A power loss could leave
  `meta.json` naming empty files.
- A saved generation that misses a record file is an error. It opened as an
  empty workspace, and the next save committed the loss (and deleted the
  Qdrant points). A reader whose generation another process replaced and
  removed during the read reads again.
- A Qdrant `404` in the middle of a scroll, or on the first page while the
  collection exists, is an error instead of an empty vector list.
- A save that would delete every Qdrant point while the workspace still has
  chunks or entities is refused.

### Graph page

- The overview of a PostgreSQL graph no longer groups every edge on each
  request (389 ms on the current GOST graph, growing with the corpus): the
  degrees are kept in `rustrag_graph_degree`, updated by every save for the
  names whose edges changed and filled once for an existing workspace. The
  overview starts at the best-connected entity in force today.
- Each hop of the graph view reads only the edges of the nodes it reached
  last, in force today; the next hop used to rescan every edge read so far.
  The view reports `is_truncated` when it stops at the node limit.
- An entity shown on the graph page merges only its rows in force today: the
  rows of an ended edition widened its window and could supply its
  description.
- `/graphs` and `/graph/label/*` run on the blocking pool instead of an
  async worker.
- On a query-only server (`--vector-ann`) `/graph/label/list`, `popular`,
  `search` and `/graph/entity/exists` answered with an empty list: they read
  the in-memory graph, which such a server does not load. They now query the
  graph store. The search uses a `pg_trgm` index when the extension can be
  installed. Popular labels rank by distinct neighbours, and the label list
  no longer repeats a name once per document.
- Merging the rows of one entity or pair checks source ids with a set; a hub
  mentioned by thousands of chunks was merged in quadratic time.
- A graph save removes orphan names by looking up only the names whose rows it
  deleted. The old statement checked every name and, on a freshly written
  graph without statistics, ran as a nested loop over all edges.

### Incremental save

- A save of a workspace with Qdrant vectors no longer reads the collection
  back. The workspace remembers the points it loaded or saved and sends only the
  deleted points, the changed windows and the new points, after one exact count
  that confirms nobody else changed the collection (otherwise the save compares
  the whole collection as before). Adding a vector to a workspace no longer
  scans the vector list once per added vector.
- A save of a PostgreSQL graph no longer reads every stored key: the store plans
  against the keys it loaded or saved, and inserts canonical names only for the
  new rows. A new table `rustrag_graph_state` holds a version per workspace that
  every save bumps; a version that moved (another process saved the graph) makes
  the save read the keys again. The first save of a graph written by an older
  release reads them once.
- `ord` (the stored order of Qdrant points and graph rows) only has to increase
  along the list now, it is no longer renumbered `0..n`: deleting the first
  document moves no other point or row, and a new record takes the next free
  number. Stored ordinals need no migration. A Qdrant scroll page holds 1024
  points with vectors or 4096 payloads (was 256).

### Query defaults

- The token budgets of the context sent to the LLM are query defaults on the
  admin page: `max_total_tokens` 12000, of which `max_entity_tokens` 1500 and
  `max_relation_tokens` 2500; what is left (at least 2000, 4000 by default) goes
  to chunks, the evidence. A request that names its own value keeps it. The
  total used to be fixed at 30000, which cannot fit the window of one LLM slot
  (a query to a large workspace failed with `exceed_context_size`), and a first
  attempt with 6000 beside entity and relation caps of 6000 and 8000 left no
  room for chunks at all (`mix` returned none). The validation refuses budgets
  that crowd the chunks out. A settings file written before the fields existed
  keeps working. The LLM service runs 4 slots of 16384 tokens.

### Hybrid search

- A query in the `mix` or `naive` mode merges the BM25 chunks with the vector
  ones by reciprocal rank fusion (`Σ 1 / (60 + rank)`). The embedding misses a
  rare exact token, such as a designation (`mpe`, `N80`) or a number from a
  table cell (`52,1`), and BM25 finds it; the list keeps its length, so the
  prompt does not grow. Before, the BM25 result was dropped as soon as the
  workspace had vectors. The admin page has a switch (`hybrid_search`, on by
  default); `local` and `global` read their chunks from the graph and are not
  changed. Retrieval itself (`retrieve`, golden tests) is untouched.

### Web page

- A workspace saved in the browser that no longer exists is forgotten. The page
  used to keep sending it, so every query answered 404 "workspace not found"
  while the selector showed "default". It now drops a name missing from
  `/workspaces` and reloads once.

### Chunking

- A chunk never starts or ends inside a word. The fixed-window strategy (`f`)
  used to cut at an arbitrary token position (85 of 96 chunks of a Russian test
  text began or ended in the middle of a word); the recursive strategy (`r`)
  fell back to single characters when a segment had no separator left. Both now
  move the edges to word boundaries, and the character level splits into whole
  words. A word longer than the window becomes one oversized chunk. Numbers and
  compound words (`0,95`, `7.11-2004`, `кто-то`) stay whole, and scripts written
  without spaces (Chinese, Japanese, Thai) still split per character. The option
  `respect_words` (library) and the job field `allow_word_cuts` (golden-file
  comparison with the reference chunkers) restore the old behaviour.

### Indexing

- Adding a document no longer scans the whole workspace: the chunks of a
  document come from an index by owner (the processed status and the
  `/documents` fallback used to walk every chunk, allocating per chunk), and
  closing editions looks only at the work of the new document. A bulk close now
  updates entities and relations in one pass instead of one pass per closed
  document.

- The LLM service in `deploy/compose.yml` runs 8 slots of 8192 tokens
  (`-np 8 -c 65536`) and samples on the GPU (`-bs`); `rustrag-reindex` sends 8
  requests at a time. With the default CPU sampler over the 262k-token
  vocabulary llama.cpp stopped at about 250 generated tokens/s whatever the
  number of slots (4, 8 and 16 gave the same); with `-bs` 8 slots give about 360.
  A 400-chunk batch with LLM extraction and gleaning takes 7.8 minutes instead
  of 11.2. Entity and relation counts stay inside the run-to-run noise of the
  unchanged server (temperature 0 is not deterministic under parallel batching).

### Responsiveness

- A long synchronous step no longer stops the async worker that runs it
  (`/health` and the other requests queued on it waited): the generation or
  database write of a save, DOCX unpacking, the exact (non-ANN) retrieval, and
  deleting or clearing documents run through `block_in_place` on the
  multi-thread runtime. Dropping a store no longer joins its thread on a worker
  either.
- Chunking and rule extraction of a document run before the workspace write
  lock (the background worker and `POST /workspaces/{name}/documents`); the
  lock covers only the insert and the save.

### Memory

- Opening a Qdrant workspace with exact retrieval decodes the points page by
  page: the peak is the decoded vectors plus one page, no longer every point
  kept as JSON until the end.
- The `rustrag-graph` service in `deploy/compose.yml` starts with
  `--vector-ann`, so it no longer loads every vector of `gost` at start (the
  graph pages read PostgreSQL by key).

### Qdrant and PostgreSQL reads

- The vectors of the candidates of an approximate query, and of a date-filtered
  view of a workspace whose vectors live in Qdrant, are fetched by point id
  (`POST /points`; the id derives from kind and logical id) instead of a payload
  filter with the ids inside, 512 per request.
- The approximate search filter no longer carries the `rustrag` marker: the
  collection belongs to the workspace and every hit is decoded by its payload
  kind and id. Counting, listing and clearing still use the marker.
- A PostgreSQL workspace whose vectors live in Qdrant no longer queries
  `rustrag_vectors` when it opens (a date view used to send every visible id in
  `id = ANY(...)`). New index `rustrag_vectors (workspace, id)` for the
  workspaces that keep their vectors in PostgreSQL.

### BM25

- A search no longer does work and allocation proportional to the corpus for
  what it does not touch: the visible set, the number of visible documents and
  the average length come from a view cached per date (cleared by any change to
  the index), scores of a query with few postings live in a hash map instead of
  an array of one score per document, and only the best `top_k` documents are
  ranked and get an id `String`. Scores and the order of equal scores are
  unchanged.

### Build

- The MongoDB and Parquet importers are Cargo features, `migrate-mongodb` and
  `migrate-parquet`, off by default. Their dependencies pull `getrandom 0.4`,
  whose build script an antivirus engine blocks on some Windows machines, so a
  plain `cargo test` could not build there. Without a feature the command
  reports how to enable it (GraphRAG CSV and JSON import without Parquet; a
  table that exists only as Parquet is an error); the API is unchanged
  (`MongoSource`, `migrate_mongodb`). The packages, the release build in CI and
  `packaging/*` enable both; CI also tests with the features on.

### Windows executable

- `rustrag.exe` carries version information (product, version, description,
  copyright) and an application manifest (no elevation, Windows 7 to 11, long
  paths). `build.rs` writes them from the package version and compiles them
  with `rc.exe` of the Windows SDK; it adds no dependencies and leaves other
  targets alone. Without `rc.exe` the build goes on with a warning;
  `RUSTRAG_REQUIRE_RESOURCES=1` (the Windows release build and CI) makes that an
  error. An executable without them is what antivirus heuristics distrust most.

### Release checks

- `packaging/sign-exe.ps1` signs `rustrag.exe` with Authenticode (`signtool`, SHA-256, RFC 3161
  timestamp) from a PFX file, a base64 secret or a store thumbprint, and verifies the signature;
  `build-windows.ps1` calls it. Without a certificate the exe stays unsigned;
  `RUSTRAG_REQUIRE_SIGNING=1` makes that an error.
- `packaging/check-release.ps1` lists the Kaspersky OpenTIP and VirusTotal links of each package and,
  with `VIRUSTOTAL_API_KEY`, fails when VirusTotal reports the file as malicious.

### Small fixes

- The reranker takes at most 256 candidates per call. With more candidates the
  scores no longer matched the chunks and the reranking was silently skipped;
  the scored chunks are now reordered and the rest follow in their order.
- The multipart request to the parser sidecar replaces control characters,
  quotes and backslashes in the file name, so a name cannot add a header or a
  part. The sidecar client is built once instead of per document.
- Calls to one LLM provider share a limit of requests in flight
  (`RUSTRAG_LLM_MAX_INFLIGHT`, 32): indexing, answers, fact checks and judges
  queue on it instead of opening a connection each.
- `users.json` and `settings.json` are written under a lock file through a
  temporary file of the writing process. A user change reads the list from disk
  first, so processes over the same data directory no longer undo each other's
  changes. The admin page escapes user names and server values, and a user name
  that the API could not have created is ignored when the list is loaded.
- The WebUI assets are served from shared bytes instead of a copy per request.
- The graph adds a neighbour without scanning the list (it was quadratic in the
  degree of a hub); `read_jsonl` and `write_jsonl` stream instead of holding the
  whole file; a failed start of the Qdrant thread is an error instead of a panic.

### All dates

- `all_dates` on `/workspaces/{name}/query` now means every edition for the
  graph and the vectors too. It searched the BM25 index over all editions but
  built the graph and the vector snapshot for `9999-12-31`, which dropped every
  edition that had ended. `Date::ALL` stands for "no date filter": windows are
  valid on it, and the Qdrant and graph stores are queried without a date.
- `serve --store-url URL --workspace NAME` checks that the workspace exists by
  reading its metadata row. It used to open the whole workspace, which read
  every record and failed on the marker of an external vector store even with
  `--vector-url` given.

### Indexing queue

- What waits for the indexing worker is limited: 256 documents and 512 MB of
  input (`RUSTRAG_QUEUE_JOBS`, `RUSTRAG_QUEUE_MB`). A request that would exceed
  the limit gets 429 with `Retry-After`, and no status row is written. A request
  that finds the queue empty is always taken. `POST /documents/upload` refuses
  before it reads the body when the queue is full, so a burst of large uploads
  no longer piles up in memory. The queue used to be unbounded.
- An upload keeps one copy of the file in memory instead of three: the request
  body is dropped after parsing and the parsed part is moved into the job.

### Login

- The PBKDF2 hash of a login (about 100 ms) runs on the blocking pool, two at a
  time, and outside the lock of the user list; creating a user and changing a
  password hash before taking that lock. A batch of wrong passwords no longer
  stops the request workers, and `/health` keeps answering.
- An unknown or disabled user is checked against a dummy hash of the same cost,
  so the answer does not come faster than for a known name.
- Failed logins are limited: 10 at once for a username and for a client address,
  one more every 6 s; the success of a login gives its token back. The limit
  answers 429 with `Retry-After`. The server now provides the client address
  to the handler (`ConnectInfo`); behind a proxy or a Docker port mapping every
  client has the address of the proxy, and the username limit still applies.

### Chunk import

- `POST /workspaces/{name}/chunks` accepts `replace: true`: the request is the
  whole document, and the records of an earlier import of the same document
  (same source and dates) are removed first. Without it a batch is added to the
  document, as before, so a corrected text of a source without dates left the
  old chunks in force next to the new ones.
- The document's `content_hash` is `metadata.content_hash` when the importer
  sends it; it used to describe only the first batch of a document sent in
  several requests.

### Query defaults

- The mode, `top_k`, `chunk_top_k` and the threshold set on the `/admin` page are
  the defaults of `/query`, `/query/stream`, `/query/data` and the Ollama
  endpoints too, not only of `/workspaces/{name}/query`. A request that names a
  value keeps it. The Ollama endpoints no longer send `mix` when the prompt has
  no mode prefix.
- The OpenAI bridge sends `mode`, `top_k` and `chunk_top_k` only when
  `DEFAULT_MODE`, `DEFAULT_TOP_K` and `DEFAULT_CHUNK_TOP_K` are set (they were
  `mix`, 8 and 8 when unset); otherwise the server's defaults apply. The compose
  file still sets all three.

### LLM

- A streamed answer is no longer cut at `LLM_TIMEOUT_SECS` (120 s) in total: a
  stream is bounded by the silence between two chunks, so a long answer that
  keeps producing text finishes, while a stalled one ends after the timeout and
  keeps the text already received. A request that returns one body keeps the
  total limit. The connection has its own limit (10 s at most).
- A `Retry-After` of a 429 or 5xx answer (seconds, at most 30) sets the pause
  before the next attempt; otherwise the pause is 200 ms and 400 ms with a random
  factor of 0.5 to 1.5, so parallel clients do not retry in step.

### Pipeline

- A cancel affects only the documents queued before it. It used to set a flag
  that stayed set when nothing was left to cancel and failed the next upload
  with "cancelled by user".
- Every job ends through one path that fails it on any error and counts it, so a
  failed stage (a status that cannot be saved, `use_llm` without a configured
  model) no longer leaves the row in `processing` or `pending` and the pipeline
  busy for good. A panic in a stage fails the document instead of stopping the
  worker.

### Streaming

- A streamed answer keeps a character that is split between two network chunks.
  The body was decoded chunk by chunk, so the Cyrillic letter cut in two
  turned into two replacement characters. Lines are cut on bytes and decoded whole, for the
  OpenAI-style SSE streams and the Ollama one.

## 0.65.0 - 2026-12-04

WebUI fixes and an admin page.

### WebUI

- The interface is RustRAG's: the page title, the sidebar brand and the icon
  and favicon no longer show LightRAG.
- The document list shows one record per source edition. A bulk import that
  posts one document in batches reuses the document id derived from the source
  and its validity window, instead of creating a document per batch.
- The graph page works on a PostgreSQL-backed workspace: `/graphs` returns a
  bounded slice (the best-connected nodes and their edges) instead of requiring
  the whole graph in memory. The Neo4j backend keeps its in-memory fallback.

### Admin

- `/admin` adds settings and user management.
- Users are stored next to the workspaces, with PBKDF2-HMAC-SHA256 password
  hashes (120 000 iterations), `admin` and `viewer` roles, and login by
  username and password. The legacy API token remains an admin credential, so
  existing deployments keep working.
- Query defaults (`mode`, `top_k`, `chunk_top_k`, `threshold`) are editable.
  They apply only when a request does not name the field.

## 0.64.1 - 2026-12-04

Deployment fix for the reindex service.

### Deployment

- `rustrag-reindex` no longer runs with `--vector-ann`. The approximate mode is
  query-only and refuses to save, so an ingest service that enabled it failed
  every document at the final save.
- `deploy/README.md` and `deploy/README.en.md` document the pinned `.deb`
  checksum.

## 0.64.0 - 2026-12-03

Candidate-scoped approximate retrieval: a query no longer costs the corpus.

### Retrieval

- `--vector-ann` fetches graph rows by key instead of loading the whole graph:
  candidate entities, their one-hop relations and the neighbour entities become
  a small per-query snapshot. The cost follows the candidate limit, not the
  number of stored records.
- The ANN search asks Qdrant for ids only and then reads the surviving vectors
  by id, so an over-fetch costs kilobytes instead of tens of megabytes of float
  vectors.
- The ANN search no longer sends a visible-id whitelist (one string per chunk,
  entity and relation) to Qdrant. The date filter runs locally on a several-times
  over-fetch, so the request body stays constant at any corpus size.
- Chunk vectors referenced by the selected entities and relations are fetched by
  id (bounded), so vector-based related-chunk selection keeps working on the
  reduced set.
- Approximate views are cached per `(workspace, date)` and invalidated by
  writes, which removes the corpus-sized workspace read per query.
- `build_snapshot` accepts an explicit record slice, which is what bounds the
  candidate path; the exact path calls it with everything.

### Deployment

- A query-only server (`--vector-ann`) no longer opens the default workspace for
  writing at startup, so it neither loads every vector nor the whole graph into
  memory.

## 0.63.0 - 2026-12-02

PostgreSQL graph backend, pre-chunked bulk ingest and a faster extraction
pipeline.

### Storage and ingestion

- PostgreSQL graph store (`store/postgres_graph`) for entities, occurrences and
  relations, selected by the `--graph-url` scheme (`postgres://`); Neo4j stays
  available for `http://` URLs.
- Shared graph keys and save planning in `store/graph_keys.rs`, so both engines
  produce identical keys and a workspace can move between them.
- Batched graph writes with indexed lookups by `(workspace, key)`,
  `(workspace, name)` and `(workspace, src|tgt)`.
- Pre-chunked ingest endpoints `/workspaces/{name}/chunks`, `/save` and
  `/close`; chunk boundaries (including table rows with merged cells) are kept
  verbatim.
- Configurable request body limit (`RUSTRAG_BODY_LIMIT_MB`) for large bulk
  imports.
- `save` flag on the index request so importers can commit once per batch.

### Extraction

- The optional gleaning pass now runs through the same concurrency gate as the
  first extraction instead of one request at a time, which removes it from the
  critical path on large documents.
- Extraction prompts return compact JSON with Russian entity descriptions and
  table cells treated as entities.

### Deployment

- Compose replaces Neo4j with `pgvector/pgvector:pg18` and the `pg-data` volume.
- USER-bge-m3 (1024 dimensions) is the default embedding model.
- Updated deployment guide and smoke test for PostgreSQL.

## 0.62.0 - 2026-12-01

The first public RustRAG release.

### Core

- Fixed-token and recursive-character chunkers with source spans and separator
  cascades.
- Unicode normalization, lookup keys, entity-name normalization and sentence
  segmentation.
- A `cl100k_base` BPE encoder compatible with the reference tokenizer.
- BM25 over lemmas, domain keywords, negation markers and optional bigrams.
- Retrieval modes `local`, `global`, `hybrid`, `mix` and `naive`, with weighted
  and vector selection plus round-robin merge.
- Context rendering, reference ids and a token-budget fitter.
- Optional dictionary morphology with an out-of-vocabulary guesser and context
  models for ambiguous readings.
- Document validity windows and dated views across chunks, entities, relations,
  vectors and assets.

### Storage and ingestion

- File workspace with generation-based atomic commits.
- PostgreSQL workspace with hash-based reconciliation.
- Qdrant vector storage and Neo4j graph storage.
- DOCX and Markdown parsers, image assets, optional Docling/MinerU PDF sidecar.
- Local rule-based graph extraction and feature-hashing embeddings.
- Optional LLM extraction through OpenAI-compatible, Ollama, Anthropic, Gemini,
  Azure and Bedrock endpoints.
- Optional embedding, reranking and vision providers.
- Asynchronous document jobs with persisted statuses, scan, recovery and source
  conflict repair.

### Serving

- Multi-workspace REST API and scoped workspace endpoints.
- Compatible document, query, graph and streaming endpoints for the bundled
  WebUI.
- Ollama-compatible chat and generation endpoints.
- Optional bearer authentication with an HS256 JWT login.
- Embedded React WebUI with document and graph management.

### Migration

- One-way import from file-backed stores, PostgreSQL, Qdrant, Neo4j, MongoDB and
  GraphRAG tables.
- Preserved document and chunk ids.
- Optional document-status and answer-cache sidecars.
- Dry-run reports with redacted credentials.

### Tooling

- Deterministic micro-benchmark matrix.
- Golden-file parity harness against the reference implementation.
- Coverage and PGO scripts.
- Debian, RPM and portable Windows packaging.
- Linux and Windows CI.
