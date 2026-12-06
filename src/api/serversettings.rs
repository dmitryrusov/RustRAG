//! The settings a server reads at start, edited on the admin page.
//!
//! Everything the server takes from its command line or its environment
//! (LLM, embeddings, the stores, indexing, the queue, authentication, LDAP,
//! ...) is described once, in [`SPECS`]: label, help, type, range, the flag
//! and the variable it comes from, the default. The page is built from that
//! table, so a setting added there appears in the interface.
//!
//! A value set on the page is stored in `<data dir>/.rustrag/server.json` and
//! wins over the command line and the environment *at the next start*:
//! [`prepare_args`] runs before the arguments are parsed, drops the flag a
//! stored value replaces and puts the value in its place (and in the variable
//! when there is one). A value that is not stored keeps coming from where it
//! came from. Nothing here changes a running server: the page shows which
//! stored values differ from the ones the server started with, and says that
//! a restart applies them.
//!
//! If the stored values ever keep the server from starting, start it with
//! `RUSTRAG_IGNORE_STORED_SETTINGS=1` (or delete `server.json`): they are left
//! unapplied and the page opens so they can be corrected.
//!
//! A stored value is checked when it is saved ([`normalize`], [`check`]) so a
//! value that would stop the server at start never gets saved.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::Serialize;
use serde_json::{json, Value};

use crate::error::{Error, Result};

/// How a value is entered and checked.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// Free text.
    Text,
    /// An address with one of these schemes.
    Url(&'static [&'static str]),
    /// A whole number in the range.
    Int(i64, i64),
    /// A number in the range.
    Float(f64, f64),
    /// On or off.
    Bool,
    /// One of the listed words.
    Choice(&'static [&'static str]),
    /// A file path on the machine of the server.
    Path,
    /// Items separated by commas.
    List,
    /// A JSON document.
    Json,
}

/// One setting.
#[derive(Clone, Copy, Debug)]
pub struct Spec {
    /// Stable name, `section.name`.
    pub key: &'static str,
    /// Section id from [`SECTIONS`].
    pub section: &'static str,
    /// Short name on the page.
    pub label: &'static str,
    /// What it does and what it needs.
    pub help: &'static str,
    /// Type and range.
    pub kind: Kind,
    /// Command-line flag, empty when there is none.
    pub cli: &'static str,
    /// Environment variable, empty when there is none.
    pub env: &'static str,
    /// Value used when neither is set; empty for "none".
    pub default: &'static str,
    /// Never shown again after it is entered.
    pub secret: bool,
    /// Warning shown with the field, empty for none.
    pub danger: &'static str,
}

#[allow(clippy::too_many_arguments)]
const fn s(
    key: &'static str,
    section: &'static str,
    label: &'static str,
    help: &'static str,
    kind: Kind,
    cli: &'static str,
    env: &'static str,
    default: &'static str,
) -> Spec {
    Spec {
        key,
        section,
        label,
        help,
        kind,
        cli,
        env,
        default,
        secret: false,
        danger: "",
    }
}

const fn secret(mut spec: Spec) -> Spec {
    spec.secret = true;
    spec
}

const fn danger(mut spec: Spec, text: &'static str) -> Spec {
    spec.danger = text;
    spec
}

const HTTP: &[&str] = &["http", "https"];
const LDAP_URL: &[&str] = &["ldap", "ldaps"];
const GRAPH_URL: &[&str] = &["http", "https", "postgres", "postgresql"];
const CHAT_KINDS: &[&str] = &[
    "openai",
    "ollama",
    "anthropic",
    "gemini",
    "azure",
    "bedrock",
];

/// The sections of the page, in order.
pub const SECTIONS: &[(&str, &str)] = &[
    ("llm", "LLM: извлечение графа и ответы"),
    ("judge", "LLM-судья цитат"),
    ("embedding", "Эмбеддинги"),
    ("rerank", "Реранкер"),
    ("vlm", "Описание изображений (VLM)"),
    ("parser", "Разбор PDF и изображений"),
    ("vector", "Векторное хранилище (Qdrant)"),
    ("graph", "Граф (PostgreSQL или Neo4j)"),
    ("indexing", "Индексирование и очередь"),
    ("server", "Сервер"),
    ("auth", "Авторизация и защита"),
    ("ldap", "LDAP / Active Directory"),
];

/// Every setting the page can change.
pub const SPECS: &[Spec] = &[
    // ---- LLM
    s("llm.base_url", "llm", "Адрес API", "Базовый адрес OpenAI-совместимого API, например http://llm:8080/v1. Нужен вместе с моделью. Пусто — LLM выключена: граф строится правилами, ответы не генерируются.", Kind::Url(HTTP), "--llm-base-url", "RUSTRAG_LLM_BASE_URL", ""),
    s("llm.model", "llm", "Модель", "Имя модели у провайдера. Нужна вместе с адресом.", Kind::Text, "--llm-model", "RUSTRAG_LLM_MODEL", ""),
    s("llm.kind", "llm", "Протокол", "Протокол провайдера; пусто — openai.", Kind::Choice(CHAT_KINDS), "--llm-kind", "RUSTRAG_LLM_KIND", "openai"),
    secret(s("llm.api_key", "llm", "Ключ API", "Ключ провайдера. После ввода не показывается.", Kind::Text, "", "RUSTRAG_LLM_API_KEY", "")),
    s("llm.timeout", "llm", "Таймаут запроса, с", "Сколько ждать ответ провайдера на один запрос.", Kind::Int(1, 3600), "--llm-timeout", "", "120"),
    s("llm.max_tokens", "llm", "Предел токенов ответа", "Верхняя граница генерируемых токенов в одном ответе.", Kind::Int(16, 131_072), "--llm-max-tokens", "", "2048"),
    s("llm.context_tokens", "llm", "Окно запроса модели, токенов", "Сколько токенов вмещает один запрос к модели вместе с ответом. 0 — спросить у сервера llama.cpp (окно одного слота: контекст сервера, делённый на число слотов). Запрос на ответ, который не помещается в окно, сжимается: из контекста убирается хвост, порядок результатов поиска не меняется. Без известного окна контекст отправляется как есть.", Kind::Int(0, 2_000_000), "", "RUSTRAG_LLM_CONTEXT_TOKENS", "0"),
    s("llm.concurrency", "llm", "Параллельных запросов на документ", "Сколько запросов к LLM идёт одновременно при индексировании одного документа (1–32). Больше, чем слотов у LLM-сервера, не ускоряет: лишние ждут.", Kind::Int(1, 32), "--llm-concurrency", "", "4"),
    s("llm.gleaning", "llm", "Второй проход извлечения (gleaning)", "Дополнительный проход LLM, который добавляет пропущенные сущности. Качество выше, индексирование примерно вдвое дольше.", Kind::Bool, "--llm-gleaning", "", "false"),
    s("llm.max_inflight", "llm", "Предел одновременных обращений к провайдеру", "Общий для процесса предел запросов к одному провайдеру (индексирование и ответы вместе).", Kind::Int(1, 256), "", "RUSTRAG_LLM_MAX_INFLIGHT", "32"),
    // ---- judge
    s("judge.base_url", "judge", "Адрес API", "Отдельный провайдер только для проверки цитат. Пусто — судит основная LLM; при сбое судьи тоже она.", Kind::Url(HTTP), "--judge-base-url", "RUSTRAG_JUDGE_BASE_URL", ""),
    s("judge.model", "judge", "Модель", "Нужна вместе с адресом.", Kind::Text, "--judge-model", "RUSTRAG_JUDGE_MODEL", ""),
    s("judge.kind", "judge", "Протокол", "Протокол судьи; пусто — openai.", Kind::Choice(CHAT_KINDS), "--judge-kind", "RUSTRAG_JUDGE_KIND", "openai"),
    secret(s("judge.api_key", "judge", "Ключ API", "Ключ судьи.", Kind::Text, "", "RUSTRAG_JUDGE_API_KEY", "")),
    s("judge.timeout", "judge", "Таймаут запроса, с", "", Kind::Int(1, 3600), "--judge-timeout", "", "120"),
    s("judge.max_tokens", "judge", "Предел токенов ответа", "", Kind::Int(16, 32_768), "--judge-max-tokens", "", "512"),
    // ---- embeddings
    s("embedding.url", "embedding", "Адрес", "Адрес эмбеддингов: OpenAI /embeddings или Ollama /api/embed. Нужен вместе с моделью. Пусто — локальные хэш-векторы (поиск по смыслу слабее).", Kind::Url(HTTP), "--embedding-url", "RUSTRAG_EMBEDDING_URL", ""),
    s("embedding.model", "embedding", "Модель", "Нужна вместе с адресом.", Kind::Text, "--embedding-model", "RUSTRAG_EMBEDDING_MODEL", ""),
    s("embedding.kind", "embedding", "Протокол", "openai, ollama или azure; пусто — openai.", Kind::Choice(&["openai", "ollama", "azure"]), "--embedding-kind", "RUSTRAG_EMBEDDING_KIND", "openai"),
    secret(s("embedding.api_key", "embedding", "Ключ API", "Ключ провайдера эмбеддингов.", Kind::Text, "", "RUSTRAG_EMBEDDING_API_KEY", "")),
    s("embedding.timeout", "embedding", "Таймаут запроса, с", "", Kind::Int(1, 3600), "--embedding-timeout", "RUSTRAG_EMBEDDING_TIMEOUT", "120"),
    s("embedding.batch", "embedding", "Текстов в запросе", "Сколько текстов уходит в одном запросе эмбеддингов.", Kind::Int(1, 512), "--embedding-batch", "RUSTRAG_EMBEDDING_BATCH", "64"),
    danger(s("embedding.dim", "embedding", "Размерность векторов", "Ожидаемая размерность ответа провайдера. Должна совпадать с размерностью уже проиндексированных воркспейсов: иначе запись и поиск по ним откажут.", Kind::Int(1, 65_536), "--embedding-dim", "RUSTRAG_EMBEDDING_DIM", ""), "Смена размерности при существующих векторах ломает запись и поиск в этих воркспейсах."),
    // ---- rerank
    s("rerank.url", "rerank", "Адрес", "Полный адрес реранкера (Cohere /v2/rerank, Jina, vLLM, TEI). Нужен вместе с моделью. Пусто — реранжирования нет, порядок выдачи прежний.", Kind::Url(HTTP), "--rerank-url", "RUSTRAG_RERANK_URL", ""),
    s("rerank.model", "rerank", "Модель", "Нужна вместе с адресом.", Kind::Text, "--rerank-model", "RUSTRAG_RERANK_MODEL", ""),
    s("rerank.kind", "rerank", "Протокол", "cohere, jina, ali или generic.", Kind::Choice(&["cohere", "jina", "ali", "generic"]), "--rerank-kind", "RUSTRAG_RERANK_KIND", "cohere"),
    secret(s("rerank.api_key", "rerank", "Ключ API", "", Kind::Text, "", "RUSTRAG_RERANK_API_KEY", "")),
    s("rerank.timeout", "rerank", "Таймаут запроса, с", "", Kind::Int(1, 600), "--rerank-timeout", "RUSTRAG_RERANK_TIMEOUT", "30"),
    s("rerank.min_score", "rerank", "Минимальная оценка", "Чанки с оценкой ниже отбрасываются.", Kind::Float(-1000.0, 1000.0), "--rerank-min-score", "RUSTRAG_RERANK_MIN_SCORE", "0"),
    // ---- VLM
    s("vlm.url", "vlm", "Адрес", "Адрес модели, описывающей изображения (/v1/chat/completions или Ollama /api/chat). Нужен вместе с моделью. Пусто — изображения остаются без описания.", Kind::Url(HTTP), "--vlm-url", "RUSTRAG_VLM_URL", ""),
    s("vlm.model", "vlm", "Модель", "Нужна вместе с адресом.", Kind::Text, "--vlm-model", "RUSTRAG_VLM_MODEL", ""),
    s("vlm.kind", "vlm", "Протокол", "openai или ollama.", Kind::Choice(&["openai", "ollama"]), "--vlm-kind", "RUSTRAG_VLM_KIND", "openai"),
    secret(s("vlm.api_key", "vlm", "Ключ API", "", Kind::Text, "", "RUSTRAG_VLM_API_KEY", "")),
    s("vlm.timeout", "vlm", "Таймаут запроса, с", "", Kind::Int(1, 3600), "--vlm-timeout", "RUSTRAG_VLM_TIMEOUT", "120"),
    s("vlm.max_tokens", "vlm", "Предел токенов описания", "", Kind::Int(16, 8192), "--vlm-max-tokens", "RUSTRAG_VLM_MAX_TOKENS", "320"),
    // ---- parser
    s("parser.url", "parser", "Адрес разборщика", "Адрес Docling или MinerU для PDF. Пусто — загрузка PDF отвечает 415.", Kind::Url(HTTP), "--parser-url", "RUSTRAG_PARSER_URL", ""),
    s("parser.kind", "parser", "Протокол", "docling или mineru.", Kind::Choice(&["docling", "mineru"]), "--parser-kind", "RUSTRAG_PARSER_KIND", "docling"),
    secret(s("parser.api_key", "parser", "Ключ API", "", Kind::Text, "", "RUSTRAG_PARSER_API_KEY", "")),
    s("parser.timeout", "parser", "Таймаут запроса, с", "", Kind::Int(1, 3600), "--parser-timeout", "RUSTRAG_PARSER_TIMEOUT", ""),
    danger(s("parser.external_images", "parser", "Скачивать внешние изображения", "Скачивать картинки, на которые ссылаются Markdown и DOCX. Запросы защищены от SSRF: только http(s), без частных и loopback-адресов, 8 МиБ.", Kind::Bool, "--allow-external-images", "RUSTRAG_EXTERNAL_IMAGES", "false"), "Сервер начнёт ходить по адресам из загружаемых документов."),
    // ---- vector store
    s("vector.url", "vector", "Адрес Qdrant", "Хранить эмбеддинги в Qdrant. Пусто — в файлах воркспейса.", Kind::Url(HTTP), "--vector-url", "", ""),
    s("vector.prefix", "vector", "Префикс коллекций", "Коллекция называется <префикс>_<воркспейс>.", Kind::Text, "--vector-prefix", "", "rustrag"),
    s("vector.collection", "vector", "Имя коллекции", "Явное имя одной коллекции вместо префикса. Нужен адрес Qdrant.", Kind::Text, "--vector-collection", "", ""),
    secret(s("vector.api_key", "vector", "Ключ API Qdrant", "", Kind::Text, "", "RUSTRAG_QDRANT_API_KEY", "")),
    s("vector.ann", "vector", "Приблизительный поиск (ANN)", "Спрашивать у Qdrant ограниченный набор кандидатов, а не загружать все векторы. Нужен адрес Qdrant. Только запросы: запись в таком режиме отказывает.", Kind::Bool, "--vector-ann", "RUSTRAG_QDRANT_ANN", "false"),
    s("vector.ann_limit", "vector", "Кандидатов на запрос", "Сколько точек просить у Qdrant на один вектор запроса при ANN.", Kind::Int(1, 10_000), "--vector-ann-limit", "", "64"),
    // ---- graph
    s("graph.url", "graph", "Адрес графа", "Хранить граф вне воркспейса: PostgreSQL (postgres://…) или Neo4j (http://…). Пусто — граф в файлах воркспейса.", Kind::Url(GRAPH_URL), "--graph-url", "", ""),
    s("graph.database", "graph", "База Neo4j", "Имя базы Neo4j. Нужен адрес графа.", Kind::Text, "--graph-database", "", "neo4j"),
    s("graph.user", "graph", "Пользователь Neo4j", "", Kind::Text, "", "RUSTRAG_NEO4J_USER", ""),
    secret(s("graph.password", "graph", "Пароль Neo4j", "", Kind::Text, "", "RUSTRAG_NEO4J_PASSWORD", "")),
    s("graph.timeout", "graph", "Таймаут Neo4j, с", "", Kind::Int(1, 86_400), "", "RUSTRAG_NEO4J_TIMEOUT", "600"),
    // ---- indexing and queue
    s("indexing.strategy", "indexing", "Стратегия разбиения", "r — рекурсивное по разделителям, f — окна фиксированного размера. Слова по границам не режутся в обеих.", Kind::Choice(&["r", "f"]), "", "RUSTRAG_INDEX_STRATEGY", "r"),
    s("indexing.size", "indexing", "Размер чанка, токенов", "Целевой размер чанка. Действует на документы, загруженные после перезапуска; проиндексированные не пересобираются.", Kind::Int(64, 32_000), "", "RUSTRAG_INDEX_SIZE", "1200"),
    s("indexing.overlap", "indexing", "Перекрытие, токенов", "Перекрытие соседних чанков; меньше размера чанка.", Kind::Int(0, 16_000), "", "RUSTRAG_INDEX_OVERLAP", "100"),
    s("indexing.profile", "indexing", "Токенизатор", "spec, en, ru, chars или tiktoken (нужен файл словаря).", Kind::Choice(&["spec", "en", "ru", "chars", "tiktoken"]), "", "RUSTRAG_INDEX_PROFILE", "ru"),
    s("indexing.cascade", "indexing", "Каскад разделителей", "Для рекурсивной стратегии: ru, rustrag, langchain или none.", Kind::Choice(&["ru", "rustrag", "langchain", "none"]), "", "RUSTRAG_INDEX_CASCADE", "ru"),
    s("indexing.phrases", "indexing", "Биграммы в BM25", "Добавлять в BM25 пары соседних лемм. Меняет индекс: уже проиндексированные документы нужно переиндексировать.", Kind::Bool, "--phrases", "", "false"),
    s("indexing.queue_jobs", "indexing", "Очередь: документов", "Сколько документов может ждать индексирования (потом 429).", Kind::Int(1, 100_000), "", "RUSTRAG_QUEUE_JOBS", "256"),
    s("indexing.queue_mb", "indexing", "Очередь: МБ", "Сколько МБ входных данных может ждать в очереди.", Kind::Int(1, 65_536), "", "RUSTRAG_QUEUE_MB", "512"),
    s("indexing.body_limit_mb", "indexing", "Предел тела запроса, МБ", "Самая большая загрузка одним запросом.", Kind::Int(1, 4096), "", "RUSTRAG_BODY_LIMIT_MB", "64"),
    s("indexing.dict", "indexing", "Словарь лемматизатора", "Путь к .lrdict(.gz). Пусто — словарь рядом с программой или только эвристика.", Kind::Path, "--dict", "RUSTRAG_DICT", ""),
    // ---- server
    danger(s("server.addr", "server", "Адрес и порт", "Адрес, на котором сервер слушает. В Docker — 0.0.0.0:8080 (наружу порт отдаёт compose).", Kind::Text, "--addr", "", "127.0.0.1:8080"), "Неверный адрес закроет доступ к серверу, в том числе к этой странице; исправлять придётся в compose."),
    s("server.compat_workspace", "server", "Воркспейс по умолчанию", "Воркспейс, с которым работает веб-интерфейс, когда заголовок RUSTRAG-WORKSPACE не задан.", Kind::Text, "--compat-workspace", "", ""),
    s("server.shutdown_timeout", "server", "Ожидание при остановке, с", "Сколько сервер ждёт текущие запросы и документ при остановке и перезапуске.", Kind::Int(1, 3600), "", "RUSTRAG_SHUTDOWN_TIMEOUT_SECS", "30"),
    s("server.cors_origins", "server", "Разрешённые origin браузера", "Через запятую: https://host:порт. Пусто — только собственные страницы сервера. * разрешает любые.", Kind::List, "", "RUSTRAG_CORS_ORIGINS", ""),
    // ---- auth
    danger(secret(s("auth.token", "auth", "Токен API", "Общий секрет оператора, не короче 16 символов. Пусто — сервер открыт, администрирование закрыто. Лучше задавать файлом (поле ниже): значение отсюда хранится в файле настроек.", Kind::Text, "", "RUSTRAG_API_TOKEN", "")), "Смена токена завершает все открытые сеансы и ломает клиентов со старым."),
    s("auth.token_file", "auth", "Файл с токеном", "Путь к файлу, первая непустая строка которого — токен (смонтированный secret).", Kind::Path, "", "RUSTRAG_API_TOKEN_FILE", ""),
    s("auth.login_attempts", "auth", "Неудачных входов подряд", "Сколько неудачных входов разрешено для имени или адреса, потом 429.", Kind::Int(1, 1000), "", "RUSTRAG_LOGIN_ATTEMPTS", "10"),
    s("auth.login_refill_secs", "auth", "Восстановление попытки, с", "Через сколько секунд возвращается одна попытка входа.", Kind::Int(1, 3600), "", "RUSTRAG_LOGIN_REFILL_SECS", "6"),
    // ---- LDAP
    s("ldap.url", "ldap", "Адрес каталога", "ldap://хост:389 или ldaps://хост:636. Пусто — вход через каталог выключен. Работает только при включённой авторизации (токен).", Kind::Url(LDAP_URL), "", "RUSTRAG_LDAP_URL", ""),
    s("ldap.starttls", "ldap", "StartTLS", "Шифровать соединение ldap:// через StartTLS.", Kind::Bool, "", "RUSTRAG_LDAP_STARTTLS", "false"),
    danger(s("ldap.tls_insecure", "ldap", "Не проверять сертификат", "Только для проверок: сертификат каталога не сверяется.", Kind::Bool, "", "RUSTRAG_LDAP_TLS_INSECURE", "false"), "Соединение с каталогом перестаёт быть защищённым от подмены."),
    s("ldap.bind_dn", "ldap", "Служебная запись (DN)", "Запись, которой ищется пользователь. Пусто — поиск анонимный.", Kind::Text, "", "RUSTRAG_LDAP_BIND_DN", ""),
    secret(s("ldap.bind_password", "ldap", "Пароль служебной записи", "Лучше файлом (поле ниже).", Kind::Text, "", "RUSTRAG_LDAP_BIND_PASSWORD", "")),
    s("ldap.bind_password_file", "ldap", "Файл с паролем служебной записи", "Путь к файлу с паролем.", Kind::Path, "", "RUSTRAG_LDAP_BIND_PASSWORD_FILE", ""),
    s("ldap.user_dn_template", "ldap", "Шаблон имени для прямого входа", "Войти сразу под этим именем, {username} заменяется (для AD: {username}@corp.example). Тогда служебная запись не нужна.", Kind::Text, "", "RUSTRAG_LDAP_USER_DN_TEMPLATE", ""),
    s("ldap.user_base", "ldap", "База поиска пользователей", "Обязательна, если задан адрес.", Kind::Text, "", "RUSTRAG_LDAP_USER_BASE", ""),
    s("ldap.user_filter", "ldap", "Фильтр пользователя", "Должен содержать {username}. AD: (&(objectClass=user)(sAMAccountName={username})).", Kind::Text, "", "RUSTRAG_LDAP_USER_FILTER", "(&(objectClass=inetOrgPerson)(uid={username}))"),
    s("ldap.username_attr", "ldap", "Атрибут имени", "Каким атрибутом называется учётная запись в RustRAG (AD: sAMAccountName).", Kind::Text, "", "RUSTRAG_LDAP_USERNAME_ATTR", "uid"),
    s("ldap.member_attr", "ldap", "Атрибут групп пользователя", "Обычно memberOf; none выключает.", Kind::Text, "", "RUSTRAG_LDAP_MEMBER_ATTR", "memberOf"),
    s("ldap.group_base", "ldap", "База поиска групп", "Если группы ищутся по участнику, а не по memberOf.", Kind::Text, "", "RUSTRAG_LDAP_GROUP_BASE", ""),
    s("ldap.group_filter", "ldap", "Фильтр групп", "Содержит {dn} или {username}.", Kind::Text, "", "RUSTRAG_LDAP_GROUP_FILTER", "(&(objectClass=groupOfNames)(member={dn}))"),
    s("ldap.admin_groups", "ldap", "Группы администраторов", "DN групп через «;».", Kind::Text, "", "RUSTRAG_LDAP_ADMIN_GROUPS", ""),
    s("ldap.viewer_groups", "ldap", "Группы читателей", "DN групп через «;». Если заданы, остальные не входят (если роль по умолчанию не viewer).", Kind::Text, "", "RUSTRAG_LDAP_VIEWER_GROUPS", ""),
    s("ldap.default_role", "ldap", "Роль вне групп", "viewer или none; пусто — viewer, если группы читателей не заданы, иначе none.", Kind::Choice(&["viewer", "none"]), "", "RUSTRAG_LDAP_DEFAULT_ROLE", ""),
    s("ldap.group_rules", "ldap", "Права на воркспейсы по группам (JSON)", "Список {\"group\": DN или \"*\", \"access\": [правила воркспейсов]}. Права записей каталога задаются только так.", Kind::Json, "", "RUSTRAG_LDAP_GROUP_RULES", ""),
    s("ldap.group_rules_file", "ldap", "Файл правил групп", "Тот же JSON в файле.", Kind::Path, "", "RUSTRAG_LDAP_GROUP_RULES_FILE", ""),
    s("ldap.timeout_secs", "ldap", "Таймаут входа, с", "", Kind::Int(1, 120), "", "RUSTRAG_LDAP_TIMEOUT_SECS", "10"),
];

/// The setting with this key.
pub fn spec(key: &str) -> Option<&'static Spec> {
    SPECS.iter().find(|spec| spec.key == key)
}

/// The text a value stands for; `None` for an empty string or null.
fn text_of(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.trim().to_string()).filter(|text| !text.is_empty()),
        Value::Number(number) => Some(number.to_string()),
        Value::Bool(flag) => Some(flag.to_string()),
        _ => None,
    }
}

fn is_truthy(text: &str) -> bool {
    matches!(
        text.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// What the page shows in place of a password inside an address.
const MASK: &str = "***";

/// An address with the password of its user info hidden, for the page.
fn mask_url(text: &str) -> String {
    let Some((scheme, rest)) = text.split_once("://") else {
        return text.to_string();
    };
    let (authority, path) = match rest.find('/') {
        Some(index) => rest.split_at(index),
        None => (rest, ""),
    };
    let Some((info, host)) = authority.rsplit_once('@') else {
        return text.to_string();
    };
    match info.split_once(':') {
        Some((user, _)) => format!("{scheme}://{user}:{MASK}@{host}{path}"),
        None => text.to_string(),
    }
}

/// An address as it is shown: with the password hidden.
fn shown_text(spec: &Spec, text: Option<String>) -> Option<String> {
    match spec.kind {
        Kind::Url(_) => text.map(|text| mask_url(&text)),
        _ => text,
    }
}

/// A web address with one of `schemes` and something after it.
fn url_problem(text: &str, schemes: &[&str]) -> Option<String> {
    let Some((scheme, rest)) = text.split_once("://") else {
        return Some(format!("нужен адрес вида {}://хост", schemes[0]));
    };
    if !schemes.contains(&scheme.to_ascii_lowercase().as_str()) {
        return Some(format!(
            "схема {scheme}:// не подходит; допустимы: {}",
            schemes.join(", ")
        ));
    }
    if rest.is_empty() || rest.starts_with('/') || text.chars().any(char::is_whitespace) {
        return Some("в адресе нет хоста или есть пробелы".to_string());
    }
    None
}

/// Check a value entered for `spec` and put it in the form it is stored in.
///
/// `Ok(None)` means the stored value is removed (null, or an empty number or
/// switch): the setting goes back to where it came from. An empty text is a
/// stored value: it switches the setting off even when the environment sets it.
///
/// # Errors
///
/// A value of the wrong type or outside the range, with the reason in Russian.
pub fn normalize(spec: &Spec, value: &Value) -> Result<Option<Value>> {
    let fail = |reason: String| Err(Error::Message(format!("{}: {reason}", spec.label)));
    if value.is_null() {
        return Ok(None);
    }
    match spec.kind {
        Kind::Int(min, max) => {
            let number = match value {
                Value::Number(number) => number.as_i64(),
                Value::String(text) if text.trim().is_empty() => return Ok(None),
                Value::String(text) => text.trim().parse::<i64>().ok(),
                _ => None,
            };
            let Some(number) = number else {
                return fail("нужно целое число".into());
            };
            if !(min..=max).contains(&number) {
                return fail(format!("допустимо от {min} до {max}"));
            }
            Ok(Some(json!(number)))
        }
        Kind::Float(min, max) => {
            let number = match value {
                Value::Number(number) => number.as_f64(),
                Value::String(text) if text.trim().is_empty() => return Ok(None),
                Value::String(text) => text.trim().replace(',', ".").parse::<f64>().ok(),
                _ => None,
            };
            let Some(number) = number.filter(|number| number.is_finite()) else {
                return fail("нужно число".into());
            };
            if number < min || number > max {
                return fail(format!("допустимо от {min} до {max}"));
            }
            Ok(Some(json!(number)))
        }
        Kind::Bool => match value {
            Value::Bool(flag) => Ok(Some(json!(flag))),
            Value::String(text) if text.trim().is_empty() => Ok(None),
            Value::String(text) if matches!(text.trim(), "true" | "false") => {
                Ok(Some(json!(text.trim() == "true")))
            }
            _ => fail("нужно «включено» или «выключено»".into()),
        },
        _ => {
            let text = match value {
                Value::String(text) => text.trim().to_string(),
                Value::Array(items) if spec.kind == Kind::List => items
                    .iter()
                    .filter_map(|item| item.as_str().map(str::trim))
                    .filter(|item| !item.is_empty())
                    .collect::<Vec<_>>()
                    .join(","),
                Value::Number(number) => number.to_string(),
                _ => return fail("нужна строка".into()),
            };
            if text.is_empty() {
                return Ok(Some(json!("")));
            }
            if text.chars().any(|ch| ch == '\0') {
                return fail("недопустимый символ".into());
            }
            match spec.kind {
                Kind::Url(schemes) => {
                    if let Some(problem) = url_problem(&text, schemes) {
                        return fail(problem);
                    }
                    if mask_url(&text) == text && text.contains(&format!(":{MASK}@")) {
                        return fail(
                            "в адресе пароль скрыт звёздочками: введите адрес с настоящим паролем"
                                .into(),
                        );
                    }
                }
                Kind::Choice(choices) => {
                    if !choices.contains(&text.as_str()) {
                        return fail(format!("допустимо: {}", choices.join(", ")));
                    }
                }
                Kind::List => {
                    let items: Vec<&str> = text
                        .split(',')
                        .map(str::trim)
                        .filter(|item| !item.is_empty())
                        .collect();
                    return Ok(Some(json!(items.join(","))));
                }
                Kind::Json => {
                    if let Err(error) = serde_json::from_str::<Value>(&text) {
                        return fail(format!("это не JSON: {error}"));
                    }
                }
                _ => {}
            }
            Ok(Some(json!(text)))
        }
    }
}

// ---------------------------------------------------------------- storage

/// `server.json` next to the settings file.
pub fn values_path(settings_path: &Path) -> PathBuf {
    settings_path.with_file_name("server.json")
}

/// The stored values; a missing or unreadable file is empty.
pub fn load_values(path: &Path) -> BTreeMap<String, Value> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return BTreeMap::new();
    };
    let Ok(Value::Object(file)) = serde_json::from_str::<Value>(&text) else {
        return BTreeMap::new();
    };
    file.get("values")
        .and_then(Value::as_object)
        .map(|values| {
            values
                .iter()
                .filter(|(key, _)| spec(key).is_some())
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect()
        })
        .unwrap_or_default()
}

/// Write the stored values atomically; the file is readable by its owner only.
///
/// # Errors
///
/// The lock or the file cannot be written.
pub fn save_values(path: &Path, values: &BTreeMap<String, Value>) -> Result<()> {
    let _lock = super::fileio::FileLock::acquire(path)?;
    let mut text = serde_json::to_string_pretty(&json!({ "values": values }))?;
    text.push('\n');
    super::fileio::write_atomic(path, &text)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

// ------------------------------------------------------------ start of the server

/// What the server started with, for one setting.
#[derive(Clone, Debug, Default)]
pub struct BootEntry {
    /// Value from the flag, the variable or the default, before the page's value.
    pub base: Option<String>,
    /// Where `base` came from: `flag`, `env` or `default`.
    pub base_source: &'static str,
    /// The stored value that was applied, if any.
    pub applied: Option<Value>,
}

impl BootEntry {
    /// The value the server runs with.
    pub fn effective(&self) -> Option<String> {
        match &self.applied {
            Some(value) => text_of(value),
            None => self.base.clone(),
        }
    }

    /// Where the running value comes from.
    pub fn source(&self) -> &'static str {
        if self.applied.is_some() {
            "ui"
        } else {
            self.base_source
        }
    }
}

/// The settings as the server started.
#[derive(Debug, Default)]
pub struct Boot {
    entries: BTreeMap<&'static str, BootEntry>,
}

impl Boot {
    /// The entry of a setting.
    pub fn entry(&self, key: &str) -> Option<&BootEntry> {
        self.entries.get(key)
    }
}

static BOOT: OnceLock<Boot> = OnceLock::new();

/// The settings as the server started; computed from the environment alone if
/// [`prepare_args`] never ran (a test, a library user).
pub fn boot() -> &'static Boot {
    BOOT.get_or_init(|| compute_boot(&[], &BTreeMap::new()))
}

fn find_flag(args: &[String], flag: &str) -> Option<Option<String>> {
    let prefix = format!("{flag}=");
    let mut found = None;
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        if arg == flag {
            found = Some(args.get(index + 1).cloned());
            index += 1;
        } else if let Some(value) = arg.strip_prefix(&prefix) {
            found = Some(Some(value.to_string()));
        }
        index += 1;
    }
    found
}

fn strip_flag(args: &mut Vec<String>, flag: &str, takes_value: bool) {
    let prefix = format!("{flag}=");
    let mut out = Vec::with_capacity(args.len());
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        if arg == flag {
            index += if takes_value { 2 } else { 1 };
            continue;
        }
        if arg.starts_with(&prefix) {
            index += 1;
            continue;
        }
        out.push(arg.clone());
        index += 1;
    }
    *args = out;
}

fn base_value(spec: &Spec, args: &[String]) -> (Option<String>, &'static str) {
    if !spec.cli.is_empty() {
        if let Some(found) = find_flag(args, spec.cli) {
            if spec.kind == Kind::Bool {
                return (Some("true".into()), "flag");
            }
            if let Some(value) = found.filter(|value| !value.trim().is_empty()) {
                return (Some(value.trim().to_string()), "flag");
            }
        }
    }
    if !spec.env.is_empty() {
        if let Ok(value) = std::env::var(spec.env) {
            let value = value.trim();
            if !value.is_empty() {
                if spec.kind == Kind::Bool {
                    let on = is_truthy(value) && value != "0";
                    return (Some(on.to_string()), "env");
                }
                return (Some(value.to_string()), "env");
            }
        }
    }
    if spec.default.is_empty() {
        (None, "default")
    } else {
        (Some(spec.default.to_string()), "default")
    }
}

fn compute_boot(args: &[String], applied: &BTreeMap<String, Value>) -> Boot {
    let mut entries = BTreeMap::new();
    for spec in SPECS {
        let (base, base_source) = base_value(spec, args);
        entries.insert(
            spec.key,
            BootEntry {
                base,
                base_source,
                applied: applied.get(spec.key).cloned(),
            },
        );
    }
    Boot { entries }
}

/// Put a stored value where the server will read it: the flag it replaces is
/// dropped and the value goes in its place and into the variable.
fn apply(spec: &Spec, value: &Value, args: &mut Vec<String>) {
    let takes_value = spec.kind != Kind::Bool;
    if !spec.cli.is_empty() {
        strip_flag(args, spec.cli, takes_value);
    }
    let Some(text) = text_of(value) else {
        // Stored empty: off, whatever the environment says.
        if !spec.env.is_empty() {
            std::env::remove_var(spec.env);
        }
        return;
    };
    if spec.kind == Kind::Bool {
        let on = text == "true";
        if on && !spec.cli.is_empty() {
            args.push(spec.cli.to_string());
        }
        if !spec.env.is_empty() {
            std::env::set_var(spec.env, if on { "1" } else { "0" });
        }
        return;
    }
    if !spec.cli.is_empty() {
        args.push(spec.cli.to_string());
        args.push(text.clone());
    }
    if !spec.env.is_empty() {
        std::env::set_var(spec.env, text);
    }
}

fn serve_position(args: &[String]) -> Option<usize> {
    let mut index = 1;
    while index < args.len() {
        let arg = &args[index];
        if arg == "serve" {
            return Some(index);
        }
        if arg == "--dict" {
            index += 2;
            continue;
        }
        if arg.starts_with('-') {
            index += 1;
            continue;
        }
        return None;
    }
    None
}

/// The data directory `serve` will use, found the way `serve` finds it.
fn data_dir_of(args: &[String]) -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("RUSTRAG_DATA_DIR") {
        if !dir.trim().is_empty() {
            return Some(PathBuf::from(dir));
        }
    }
    if find_flag(args, "--store-url").is_some() {
        return None;
    }
    if let Some(Some(root)) = find_flag(args, "--root") {
        return Some(PathBuf::from(root));
    }
    if let Some(Some(workspace)) = find_flag(args, "--workspace") {
        let path = Path::new(&workspace);
        return Some(
            path.parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .map_or_else(|| PathBuf::from("."), Path::to_path_buf),
        );
    }
    None
}

/// Apply the values stored on the admin page to the command line and the
/// environment of `serve`, before the arguments are parsed. Other commands,
/// and a `serve` without a data directory, are returned unchanged.
pub fn prepare_args(args: Vec<OsString>) -> Vec<OsString> {
    let strings: Vec<String> = args
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    if serve_position(&strings).is_none() {
        return args;
    }
    // A way out when the stored values keep the server from starting: with
    // `RUSTRAG_IGNORE_STORED_SETTINGS=1` they are left unapplied (and untouched),
    // so the page opens and they can be corrected.
    let ignore =
        std::env::var("RUSTRAG_IGNORE_STORED_SETTINGS").is_ok_and(|value| is_truthy(&value));
    let saved = if ignore {
        eprintln!("rustrag: RUSTRAG_IGNORE_STORED_SETTINGS is set, the settings stored on the admin page are not applied");
        BTreeMap::new()
    } else {
        data_dir_of(&strings)
            .map(|dir| load_values(&dir.join(".rustrag").join("server.json")))
            .unwrap_or_default()
    };
    let mut applied = BTreeMap::new();
    for (key, value) in saved {
        if let Some(spec) = spec(&key) {
            if let Ok(Some(value)) = normalize(spec, &value) {
                applied.insert(key, value);
            }
        }
    }
    if !applied.is_empty() {
        let keys: Vec<&str> = applied.keys().map(String::as_str).collect();
        eprintln!(
            "rustrag: settings from the admin page applied: {}",
            keys.join(", ")
        );
    }
    let boot = compute_boot(&strings, &applied);
    let mut rewritten = strings;
    for (key, value) in &applied {
        if let Some(spec) = spec(key) {
            apply(spec, value, &mut rewritten);
        }
    }
    let _ = BOOT.set(boot);
    rewritten.into_iter().map(OsString::from).collect()
}

// ----------------------------------------------------------------- the page

/// A problem or a note about a value.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Issue {
    /// Setting it is about; none for a problem of several.
    pub key: Option<String>,
    /// `error` stops the save, `warning` and `info` do not.
    pub level: &'static str,
    /// What is wrong and what to do.
    pub message: String,
}

fn issue(key: Option<&str>, level: &'static str, message: impl Into<String>) -> Issue {
    Issue {
        key: key.map(str::to_string),
        level,
        message: message.into(),
    }
}

fn kind_json(kind: Kind) -> Value {
    match kind {
        Kind::Text => json!({ "type": "text" }),
        Kind::Url(schemes) => json!({ "type": "url", "schemes": schemes }),
        Kind::Int(min, max) => json!({ "type": "int", "min": min, "max": max }),
        Kind::Float(min, max) => json!({ "type": "float", "min": min, "max": max }),
        Kind::Bool => json!({ "type": "bool" }),
        Kind::Choice(choices) => json!({ "type": "choice", "choices": choices }),
        Kind::Path => json!({ "type": "path" }),
        Kind::List => json!({ "type": "list" }),
        Kind::Json => json!({ "type": "json" }),
    }
}

/// The stored value differs from the one the server runs with.
fn is_pending(key: &str, saved: &BTreeMap<String, Value>) -> bool {
    let running = boot().entry(key).and_then(|entry| entry.applied.as_ref());
    saved.get(key) != running
}

/// Keys whose stored value is not the running one.
pub fn pending(saved: &BTreeMap<String, Value>) -> Vec<&'static str> {
    SPECS
        .iter()
        .filter(|spec| is_pending(spec.key, saved))
        .map(|spec| spec.key)
        .collect()
}

/// Everything the page needs: sections, settings with the running and stored
/// values, and which stored values wait for a restart. Secrets are never
/// included, only whether one is set.
pub fn snapshot(saved: &BTreeMap<String, Value>) -> Value {
    let boot = boot();
    let sections: Vec<Value> = SECTIONS
        .iter()
        .map(|(id, title)| {
            let settings: Vec<Value> = SPECS
                .iter()
                .filter(|spec| spec.section == *id)
                .map(|spec| {
                    let entry = boot.entry(spec.key).cloned().unwrap_or_default();
                    let hide = spec.secret;
                    let shown = |text: Option<String>| {
                        if hide {
                            Value::Null
                        } else {
                            json!(shown_text(spec, text))
                        }
                    };
                    json!({
                        "key": spec.key,
                        "label": spec.label,
                        "help": spec.help,
                        "kind": kind_json(spec.kind),
                        "secret": spec.secret,
                        "danger": spec.danger,
                        "default": spec.default,
                        "cli": spec.cli,
                        "env": spec.env,
                        "source": entry.source(),
                        "effective": shown(entry.effective()),
                        "base": shown(entry.base.clone()),
                        "base_source": entry.base_source,
                        "is_set": entry.effective().is_some(),
                        "saved": if hide {
                            Value::Null
                        } else {
                            match saved.get(spec.key) {
                                Some(Value::String(text)) => json!(shown_text(spec, Some(text.clone()))),
                                Some(other) => other.clone(),
                                None => Value::Null,
                            }
                        },
                        "saved_set": saved.contains_key(spec.key),
                        "pending": is_pending(spec.key, saved),
                    })
                })
                .collect();
            json!({ "id": id, "title": title, "settings": settings })
        })
        .collect();
    json!({
        "sections": sections,
        "pending": pending(saved),
        "supervised": supervised(),
    })
}

/// Whether the server runs under something that starts it again when it exits
/// (`restart: unless-stopped`, systemd `Restart=always`): the restart button
/// only works then.
pub fn supervised() -> bool {
    std::env::var("RUSTRAG_RESTART_SUPERVISED").is_ok_and(|value| is_truthy(&value))
}

/// The values the server would use after a restart: stored values over what the
/// server started with. Secrets are included: this is for checks and probes
/// inside the server, never for a response.
pub fn effective_after(saved: &BTreeMap<String, Value>) -> BTreeMap<&'static str, Option<String>> {
    let boot = boot();
    SPECS
        .iter()
        .map(|spec| {
            let value = match saved.get(spec.key) {
                Some(value) => text_of(value),
                None => boot.entry(spec.key).and_then(|entry| entry.base.clone()),
            };
            (spec.key, value)
        })
        .collect()
}

/// Check the whole set of values as the server would use it after a restart.
///
/// Errors are what would stop the server at start or make a feature unusable;
/// warnings are legal but probably not wanted.
pub fn check(saved: &BTreeMap<String, Value>) -> Vec<Issue> {
    let effective = effective_after(saved);
    let get = |key: &str| -> Option<String> { effective.get(key).cloned().flatten() };
    let has = |key: &str| get(key).is_some();
    let mut issues = Vec::new();

    for (first, second, what) in [
        ("llm.base_url", "llm.model", "LLM"),
        ("judge.base_url", "judge.model", "LLM-судья"),
        ("embedding.url", "embedding.model", "Эмбеддинги"),
        ("rerank.url", "rerank.model", "Реранкер"),
        ("vlm.url", "vlm.model", "VLM"),
    ] {
        if has(first) != has(second) {
            let missing = if has(first) { second } else { first };
            let label = spec(missing).map_or(missing, |spec| spec.label);
            issues.push(issue(
                Some(missing),
                "error",
                format!("{what}: адрес и модель задаются вместе; не хватает поля «{label}»"),
            ));
        }
    }
    if get("llm.kind").as_deref() == Some("bedrock") && has("llm.base_url") {
        issues.push(issue(
            Some("llm.base_url"),
            "info",
            "Для bedrock адрес не нужен: берётся из AWS_REGION.",
        ));
    }
    if get("vector.ann").as_deref() == Some("true") && !has("vector.url") {
        issues.push(issue(
            Some("vector.ann"),
            "error",
            "Приблизительный поиск нужен адрес Qdrant (поле «Адрес Qdrant»).",
        ));
    }
    if has("vector.collection") && !has("vector.url") {
        issues.push(issue(
            Some("vector.collection"),
            "error",
            "Имя коллекции задаётся вместе с адресом Qdrant.",
        ));
    }
    if has("vector.url") && get("vector.ann").as_deref() != Some("true") {
        issues.push(issue(Some("vector.url"), "info", "Без приблизительного поиска сервер при открытии воркспейса читает все векторы из Qdrant: на большом корпусе это долго и занимает память."));
    }
    if get("graph.database")
        .as_deref()
        .is_some_and(|name| name != "neo4j")
        && !has("graph.url")
    {
        issues.push(issue(
            Some("graph.database"),
            "error",
            "База Neo4j задаётся вместе с адресом графа.",
        ));
    }
    if let Some(url) = get("graph.url") {
        if (url.starts_with("postgres://") || url.starts_with("postgresql://"))
            && (has("graph.user") || has("graph.password"))
        {
            issues.push(issue(Some("graph.user"), "warning", "Пользователь и пароль Neo4j не используются: граф в PostgreSQL берёт их из адреса."));
        }
    }
    if let (Some(size), Some(overlap)) = (
        get("indexing.size").and_then(|text| text.parse::<i64>().ok()),
        get("indexing.overlap").and_then(|text| text.parse::<i64>().ok()),
    ) {
        if overlap >= size {
            issues.push(issue(
                Some("indexing.overlap"),
                "error",
                "Перекрытие должно быть меньше размера чанка.",
            ));
        } else if overlap * 2 > size {
            issues.push(issue(
                Some("indexing.overlap"),
                "warning",
                "Перекрытие больше половины чанка: индекс заметно разрастётся.",
            ));
        }
        if size < 200 {
            issues.push(issue(
                Some("indexing.size"),
                "warning",
                "Очень маленькие чанки теряют контекст и плодят сущности.",
            ));
        }
    }
    if get("indexing.profile").as_deref() == Some("tiktoken")
        && !Path::new("data/cl100k_base.tiktoken").exists()
    {
        issues.push(issue(Some("indexing.profile"), "warning", "Для tiktoken нужен файл словаря data/cl100k_base.tiktoken; рядом с сервером его не нашли."));
    }
    if get("indexing.strategy").as_deref() == Some("f")
        && get("indexing.cascade")
            .as_deref()
            .is_some_and(|name| name != "ru")
    {
        issues.push(issue(Some("indexing.cascade"), "info", "Каскад разделителей относится к рекурсивной стратегии; при окнах фиксированного размера не используется."));
    }
    if let Some(addr) = get("server.addr") {
        if addr.parse::<std::net::SocketAddr>().is_err() {
            issues.push(issue(
                Some("server.addr"),
                "error",
                "Нужен адрес вида 0.0.0.0:8080 (IP и порт).",
            ));
        }
    }
    if let Some(origins) = get("server.cors_origins") {
        for origin in origins
            .split(',')
            .map(str::trim)
            .filter(|origin| !origin.is_empty())
        {
            if origin == "*" {
                issues.push(issue(Some("server.cors_origins"), "warning", "* разрешает запросы с любого сайта: страница в интернете сможет обращаться к серверу из браузера пользователя."));
            } else if url_problem(origin, HTTP).is_some()
                || origin.trim_end_matches('/').matches('/').count() > 2
            {
                issues.push(issue(
                    Some("server.cors_origins"),
                    "error",
                    format!("«{origin}» не похоже на origin: нужно https://хост[:порт] без пути."),
                ));
            }
        }
    }
    let token = get("auth.token");
    if let Some(token) = &token {
        if token.chars().count() < 16 {
            issues.push(issue(
                Some("auth.token"),
                "error",
                "Токен короче 16 символов: сервер откажется стартовать.",
            ));
        }
    }
    if token.is_none() && !has("auth.token_file") {
        issues.push(issue(Some("auth.token"), "warning", "Токен не задан: сервер открыт всем, кто достанет до порта, а вход через LDAP и управление пользователями недоступны."));
    }
    if has("ldap.url") && token.is_none() && !has("auth.token_file") {
        issues.push(issue(Some("ldap.url"), "warning", "Вход через каталог работает только при включённой авторизации: задайте токен или файл с токеном."));
    }
    for key in [
        "auth.token_file",
        "ldap.bind_password_file",
        "ldap.group_rules_file",
        "indexing.dict",
    ] {
        if let Some(path) = get(key) {
            if !Path::new(&path).is_file() {
                let label = spec(key).map_or(key, |spec| spec.label);
                issues.push(issue(
                    Some(key),
                    "error",
                    format!("«{label}»: файла {path} нет на машине сервера (или он не файл)."),
                ));
            }
        }
    }
    if has("ldap.url") {
        let lookup = |name: &str| -> Option<String> {
            SPECS
                .iter()
                .find(|spec| spec.env == name)
                .and_then(|spec| get(spec.key))
        };
        if let Err(error) = super::ldap::LdapConfig::from_lookup(lookup) {
            issues.push(issue(Some("ldap.url"), "error", format!("LDAP: {error}")));
        }
        if get("ldap.tls_insecure").as_deref() == Some("true") {
            issues.push(issue(
                Some("ldap.tls_insecure"),
                "warning",
                "Сертификат каталога не проверяется.",
            ));
        }
        if get("ldap.url").is_some_and(|url| url.starts_with("ldap://"))
            && get("ldap.starttls").as_deref() != Some("true")
        {
            issues.push(issue(Some("ldap.url"), "warning", "Пароли пользователей пойдут к каталогу открытым текстом: включите StartTLS или используйте ldaps://."));
        }
    } else {
        for key in [
            "ldap.user_base",
            "ldap.bind_dn",
            "ldap.admin_groups",
            "ldap.viewer_groups",
            "ldap.group_rules",
            "ldap.group_rules_file",
        ] {
            if has(key) {
                issues.push(issue(
                    Some(key),
                    "info",
                    "Настройки каталога не действуют, пока не задан адрес каталога.",
                ));
                break;
            }
        }
    }
    if get("llm.concurrency")
        .and_then(|text| text.parse::<i64>().ok())
        .is_some_and(|n| n > 8)
    {
        issues.push(issue(Some("llm.concurrency"), "info", "Больше 8 параллельных запросов имеет смысл только если LLM-сервер держит столько слотов; проверка подключения покажет число слотов."));
    }
    if get("embedding.dim").is_some() && !has("embedding.url") {
        issues.push(issue(
            Some("embedding.dim"),
            "warning",
            "Размерность без адреса эмбеддингов не используется: векторы строит локальный хэш.",
        ));
    }
    if get("llm.gleaning").as_deref() == Some("true") && !has("llm.base_url") {
        issues.push(issue(
            Some("llm.gleaning"),
            "warning",
            "Второй проход не работает без LLM.",
        ));
    }
    if get("rerank.min_score")
        .and_then(|text| text.parse::<f64>().ok())
        .is_some_and(|score| score > 1.0)
        && get("rerank.kind").as_deref() != Some("generic")
    {
        issues.push(issue(Some("rerank.min_score"), "warning", "Оценки реранкера этого протокола лежат в 0–1: при значении больше 1 отбросятся все чанки."));
    }
    issues
}

/// Wake the shutdown of the server; it exits and its supervisor starts it again.
pub fn request_restart() {
    restart_signal().notify_waiters();
    restart_signal().notify_one();
}

fn restart_signal() -> &'static tokio::sync::Notify {
    static SIGNAL: OnceLock<tokio::sync::Notify> = OnceLock::new();
    SIGNAL.get_or_init(tokio::sync::Notify::new)
}

/// Resolves when [`request_restart`] is called.
pub async fn restart_requested() {
    restart_signal().notified().await;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|arg| (*arg).to_string()).collect()
    }

    fn spec_of(key: &str) -> &'static Spec {
        spec(key).unwrap()
    }

    #[test]
    fn every_setting_is_described_once_and_belongs_to_a_section() {
        let mut keys = std::collections::HashSet::new();
        for spec in SPECS {
            assert!(keys.insert(spec.key), "{} is listed twice", spec.key);
            assert!(
                SECTIONS.iter().any(|(id, _)| *id == spec.section),
                "{}",
                spec.key
            );
            assert!(spec.key.starts_with(spec.section), "{}", spec.key);
            assert!(!spec.label.is_empty());
            assert!(
                !spec.cli.is_empty() || !spec.env.is_empty(),
                "{} has nowhere to come from",
                spec.key
            );
            if !spec.default.is_empty() {
                // A default must be a value the page would accept.
                let value = serde_json::Value::String(spec.default.to_string());
                assert!(normalize(spec, &value).is_ok(), "default of {}", spec.key);
            }
        }
        for (id, _) in SECTIONS {
            assert!(
                SPECS.iter().any(|spec| spec.section == *id),
                "empty section {id}"
            );
        }
    }

    #[test]
    fn values_are_checked_and_stored_in_one_form() {
        let int = spec_of("llm.concurrency");
        assert_eq!(normalize(int, &json!(8)).unwrap(), Some(json!(8)));
        assert_eq!(normalize(int, &json!(" 8 ")).unwrap(), Some(json!(8)));
        assert!(normalize(int, &json!(0))
            .unwrap_err()
            .to_string()
            .contains("от 1 до 32"));
        assert!(normalize(int, &json!(33)).is_err());
        assert!(normalize(int, &json!("many")).is_err());
        assert_eq!(
            normalize(int, &json!("")).unwrap(),
            None,
            "an empty number goes back to its source"
        );
        assert_eq!(normalize(int, &Value::Null).unwrap(), None);

        let flag = spec_of("llm.gleaning");
        assert_eq!(normalize(flag, &json!(true)).unwrap(), Some(json!(true)));
        assert_eq!(
            normalize(flag, &json!("false")).unwrap(),
            Some(json!(false))
        );
        assert!(normalize(flag, &json!("maybe")).is_err());

        let url = spec_of("llm.base_url");
        assert_eq!(
            normalize(url, &json!(" http://llm:8080/v1 ")).unwrap(),
            Some(json!("http://llm:8080/v1"))
        );
        assert_eq!(
            normalize(url, &json!("")).unwrap(),
            Some(json!("")),
            "an empty text switches the feature off"
        );
        for bad in [
            "llm:8080",
            "ftp://llm",
            "http://",
            "http:///x",
            "http://a b",
        ] {
            assert!(normalize(url, &json!(bad)).is_err(), "{bad}");
        }
        assert!(normalize(spec_of("graph.url"), &json!("postgres://u:p@db/x")).is_ok());

        let choice = spec_of("llm.kind");
        assert!(normalize(choice, &json!("ollama")).is_ok());
        assert!(normalize(choice, &json!("llama"))
            .unwrap_err()
            .to_string()
            .contains("допустимо"));

        let list = spec_of("server.cors_origins");
        assert_eq!(
            normalize(list, &json!(" https://a:1 , ,https://b ")).unwrap(),
            Some(json!("https://a:1,https://b"))
        );
        assert_eq!(
            normalize(list, &json!(["https://a", " https://b "])).unwrap(),
            Some(json!("https://a,https://b"))
        );

        let float = spec_of("rerank.min_score");
        assert_eq!(normalize(float, &json!("0,25")).unwrap(), Some(json!(0.25)));
        assert!(normalize(float, &json!(1e9)).is_err());

        let rules = spec_of("ldap.group_rules");
        assert!(normalize(rules, &json!("[]")).is_ok());
        assert!(normalize(rules, &json!("{oops"))
            .unwrap_err()
            .to_string()
            .contains("JSON"));
    }

    #[test]
    fn a_stored_value_replaces_the_flag_and_the_variable() {
        let mut list = args(&[
            "rustrag",
            "serve",
            "--llm-timeout",
            "300",
            "--llm-gleaning",
            "--addr=0.0.0.0:8080",
            "--root",
            "/data",
        ]);
        apply(spec_of("llm.timeout"), &json!(45), &mut list);
        assert_eq!(find_flag(&list, "--llm-timeout"), Some(Some("45".into())));
        assert_eq!(
            list.iter().filter(|arg| *arg == "--llm-timeout").count(),
            1,
            "the old flag is gone"
        );
        apply(spec_of("llm.gleaning"), &json!(false), &mut list);
        assert!(
            find_flag(&list, "--llm-gleaning").is_none(),
            "off removes the switch"
        );
        apply(spec_of("server.addr"), &json!("127.0.0.1:9000"), &mut list);
        assert_eq!(
            find_flag(&list, "--addr"),
            Some(Some("127.0.0.1:9000".into()))
        );
        assert!(!list.iter().any(|arg| arg.starts_with("--addr=")));
        assert_eq!(
            find_flag(&list, "--root"),
            Some(Some("/data".into())),
            "other flags stay"
        );
        apply(spec_of("llm.gleaning"), &json!(true), &mut list);
        assert!(find_flag(&list, "--llm-gleaning").is_some());
        // Stored empty: the flag goes and nothing replaces it.
        apply(spec_of("llm.model"), &json!(""), &mut list);
        assert!(find_flag(&list, "--llm-model").is_none());
    }

    #[test]
    fn a_stored_value_is_found_where_the_flag_was() {
        let list = args(&[
            "rustrag",
            "--dict",
            "d.gz",
            "serve",
            "--llm-concurrency=2",
            "--vector-ann",
            "--workspace",
            "/data/ws/gost",
        ]);
        assert_eq!(serve_position(&list), Some(3));
        assert_eq!(
            base_value(spec_of("llm.concurrency"), &list),
            (Some("2".into()), "flag")
        );
        assert_eq!(
            base_value(spec_of("vector.ann"), &list),
            (Some("true".into()), "flag")
        );
        assert_eq!(
            base_value(spec_of("llm.timeout"), &list),
            (Some("120".into()), "default")
        );
        assert_eq!(base_value(spec_of("llm.model"), &list), (None, "default"));
        assert_eq!(data_dir_of(&list), Some(PathBuf::from("/data/ws")));
        assert_eq!(serve_position(&args(&["rustrag", "chunk", "serve"])), None);
        assert_eq!(serve_position(&args(&["rustrag", "--version"])), None);
    }

    #[test]
    fn pending_is_what_differs_from_the_running_values() {
        let mut saved = BTreeMap::new();
        assert!(pending(&saved).is_empty(), "nothing stored, nothing waits");
        saved.insert("llm.timeout".to_string(), json!(45));
        assert_eq!(pending(&saved), vec!["llm.timeout"]);
        // A key the server started with is not pending.
        let running = boot()
            .entry("llm.timeout")
            .and_then(|entry| entry.applied.clone());
        if let Some(value) = running {
            saved.insert("llm.timeout".to_string(), value);
            assert!(pending(&saved).is_empty());
        }
    }

    #[test]
    fn a_password_inside_an_address_is_hidden_and_cannot_be_saved_hidden() {
        assert_eq!(
            mask_url("postgres://postgres:s3cret@db:5432/rustrag"),
            "postgres://postgres:***@db:5432/rustrag"
        );
        assert_eq!(mask_url("http://qdrant:6333"), "http://qdrant:6333");
        assert_eq!(mask_url("http://user@host/x"), "http://user@host/x");
        let url = spec_of("graph.url");
        assert!(normalize(url, &json!("postgres://u:s3cret@db/x")).is_ok());
        let error = normalize(url, &json!("postgres://u:***@db/x"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("пароль скрыт"), "{error}");
        let mut saved = BTreeMap::new();
        saved.insert("graph.url".to_string(), json!("postgres://u:s3cret@db/x"));
        let text = snapshot(&saved).to_string();
        assert!(!text.contains("s3cret"), "the password reached the page");
        assert!(text.contains("postgres://u:***@db/x"));
    }

    #[test]
    fn the_snapshot_never_carries_a_secret() {
        let mut saved = BTreeMap::new();
        saved.insert("llm.api_key".to_string(), json!("sk-very-secret"));
        saved.insert("llm.model".to_string(), json!("gemma"));
        let text = snapshot(&saved).to_string();
        assert!(!text.contains("sk-very-secret"));
        assert!(text.contains("gemma"));
        let snap = snapshot(&saved);
        let key = snap["sections"][0]["settings"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["key"] == "llm.api_key")
            .unwrap();
        assert_eq!(key["saved_set"], json!(true));
        assert!(key["saved"].is_null());
    }

    #[test]
    fn checks_catch_what_would_stop_the_server_or_waste_the_feature() {
        let mut saved: BTreeMap<String, Value> = BTreeMap::new();
        let errors = |saved: &BTreeMap<String, Value>| -> Vec<String> {
            check(saved)
                .into_iter()
                .filter(|i| i.level == "error")
                .filter_map(|i| i.key)
                .collect()
        };
        saved.insert("llm.base_url".into(), json!("http://llm:8080/v1"));
        saved.insert("llm.model".into(), json!(""));
        assert_eq!(
            errors(&saved),
            vec!["llm.model"],
            "an address without a model"
        );
        saved.insert("llm.model".into(), json!("gemma"));
        assert!(errors(&saved).is_empty());

        saved.insert("vector.ann".into(), json!(true));
        saved.insert("vector.url".into(), json!(""));
        assert_eq!(errors(&saved), vec!["vector.ann"]);
        saved.remove("vector.ann");
        saved.remove("vector.url");

        saved.insert("indexing.size".into(), json!(300));
        saved.insert("indexing.overlap".into(), json!(300));
        assert_eq!(errors(&saved), vec!["indexing.overlap"]);
        saved.insert("indexing.overlap".into(), json!(100));
        assert!(errors(&saved).is_empty());

        saved.insert("server.addr".into(), json!("localhost"));
        assert_eq!(errors(&saved), vec!["server.addr"]);
        saved.insert("server.addr".into(), json!("0.0.0.0:8080"));
        saved.insert(
            "server.cors_origins".into(),
            json!("https://a.example,not-an-origin"),
        );
        assert_eq!(errors(&saved), vec!["server.cors_origins"]);
        saved.insert("server.cors_origins".into(), json!("*"));
        assert!(errors(&saved).is_empty());
        assert!(check(&saved)
            .iter()
            .any(|i| i.level == "warning" && i.key.as_deref() == Some("server.cors_origins")));
        saved.remove("server.cors_origins");

        saved.insert("auth.token".into(), json!("short"));
        assert_eq!(errors(&saved), vec!["auth.token"]);
        saved.insert("auth.token".into(), json!("a-token-of-good-length-123"));
        assert!(errors(&saved).is_empty());
        saved.insert("auth.token_file".into(), json!("/definitely/not/here"));
        assert_eq!(errors(&saved), vec!["auth.token_file"]);
        saved.remove("auth.token_file");

        saved.insert("ldap.url".into(), json!("ldap://dir:389"));
        assert!(
            errors(&saved).contains(&"ldap.url".to_string()),
            "the user base is required"
        );
        saved.insert("ldap.user_base".into(), json!("dc=example,dc=org"));
        assert!(errors(&saved).is_empty());
        saved.insert("ldap.group_rules".into(), json!(r#"[{"group": ""}]"#));
        assert!(
            errors(&saved).contains(&"ldap.url".to_string()),
            "a bad rule file stops the server at start"
        );
    }

    #[test]
    fn the_file_keeps_only_known_keys_and_is_written_back_unchanged() {
        let dir =
            std::env::temp_dir().join(format!("rustrag-server-values-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("server.json");
        let mut values = BTreeMap::new();
        values.insert("llm.timeout".to_string(), json!(45));
        values.insert("llm.model".to_string(), json!("gemma"));
        save_values(&path, &values).unwrap();
        assert_eq!(load_values(&path), values);
        std::fs::write(&path, r#"{"values":{"llm.timeout":9,"made.up":1}}"#).unwrap();
        let loaded = load_values(&path);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded["llm.timeout"], json!(9));
        std::fs::write(&path, "garbage").unwrap();
        assert!(load_values(&path).is_empty());
        assert_eq!(
            values_path(Path::new("/d/.rustrag/settings.json")),
            PathBuf::from("/d/.rustrag/server.json")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
