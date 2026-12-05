//! Connection checks for the settings page.
//!
//! Each check takes the values a setting would have after a restart (stored
//! values over what the server started with, edits not yet saved included) and
//! tries the real thing: a one-token answer from the LLM, an embedding of one
//! sentence, a request to Qdrant, a connection to PostgreSQL, a bind to the
//! directory. A check never changes anything and never returns a secret.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{json, Value};

type Effective = BTreeMap<&'static str, Option<String>>;

/// Longest one check may take.
const LIMIT: Duration = Duration::from_secs(25);

/// What a check found.
#[derive(Debug, Serialize)]
pub(super) struct ProbeResult {
    /// The service did what the setting expects.
    pub ok: bool,
    /// One line for the page.
    pub message: String,
    /// More lines: slots, models, dimensions, warnings.
    pub details: Vec<String>,
}

fn done(message: impl Into<String>) -> ProbeResult {
    ProbeResult {
        ok: true,
        message: message.into(),
        details: Vec::new(),
    }
}

fn failed(message: impl Into<String>) -> ProbeResult {
    ProbeResult {
        ok: false,
        message: message.into(),
        details: Vec::new(),
    }
}

fn get(effective: &Effective, key: &str) -> Option<String> {
    effective.get(key).cloned().flatten()
}

fn client(timeout: Duration) -> Option<reqwest::Client> {
    reqwest::Client::builder().timeout(timeout).build().ok()
}

/// `scheme://host[:port]` of an address.
fn origin(url: &str) -> String {
    match url.split_once("://") {
        Some((scheme, rest)) => {
            format!("{scheme}://{}", rest.split('/').next().unwrap_or_default())
        }
        None => url.to_string(),
    }
}

/// A network error without the address it was about (it may hold a user name).
fn network_error(error: &reqwest::Error) -> String {
    if error.is_timeout() {
        "сервер не ответил вовремя".to_string()
    } else if error.is_connect() {
        "нет соединения: адрес не отвечает или закрыт файрволом".to_string()
    } else {
        "запрос не удался".to_string()
    }
}

fn status_text(status: reqwest::StatusCode) -> String {
    match status.as_u16() {
        401 | 403 => format!("HTTP {}: ключ не принят или нет прав", status.as_u16()),
        404 => "HTTP 404: адрес или модель не найдены".to_string(),
        400 | 422 => format!(
            "HTTP {}: сервер отклонил запрос (проверьте модель и протокол)",
            status.as_u16()
        ),
        code if code >= 500 => format!("HTTP {code}: сервер отвечает ошибкой"),
        code => format!("HTTP {code}"),
    }
}

/// Run the check named `target`; `None` for a name that is not one.
pub(super) async fn run(target: &str, effective: &Effective) -> Option<ProbeResult> {
    let work = async {
        match target {
            "llm" => Some(chat("llm", effective).await),
            "judge" => Some(chat("judge", effective).await),
            "embedding" => Some(embedding(effective).await),
            "rerank" => Some(rerank(effective).await),
            "vlm" => {
                Some(reach_section("vlm", "url", effective, "модель описания изображений").await)
            }
            "parser" => Some(parser(effective).await),
            "vector" => Some(vector(effective).await),
            "graph" => Some(graph(effective).await),
            "ldap" => Some(ldap(effective).await),
            _ => None,
        }
    };
    match tokio::time::timeout(LIMIT, work).await {
        Ok(result) => result,
        Err(_) => Some(failed("проверка не уложилась в 25 секунд")),
    }
}

async fn chat(prefix: &str, effective: &Effective) -> ProbeResult {
    let (Some(base), Some(model)) = (
        get(effective, &format!("{prefix}.base_url")),
        get(effective, &format!("{prefix}.model")),
    ) else {
        return failed("Адрес и модель не заданы: проверять нечего.");
    };
    let kind = get(effective, &format!("{prefix}.kind")).unwrap_or_else(|| "openai".into());
    let key = get(effective, &format!("{prefix}.api_key"));
    let timeout = get(effective, &format!("{prefix}.timeout"))
        .and_then(|text| text.parse::<u64>().ok())
        .unwrap_or(20)
        .clamp(1, 20);
    let Some(http) = client(Duration::from_secs(timeout)) else {
        return failed("не удалось создать HTTP-клиент");
    };
    let base = base.trim_end_matches('/').to_string();
    let started = Instant::now();
    match kind.as_str() {
        "openai" => {
            let body = json!({
                "model": model,
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
                "stream": false
            });
            let mut request = http.post(format!("{base}/chat/completions")).json(&body);
            if let Some(key) = &key {
                request = request.bearer_auth(key);
            }
            match request.send().await {
                Ok(response) if response.status().is_success() => {
                    let mut result = done(format!(
                        "LLM отвечает: модель {model}, {} мс на ответ в один токен.",
                        started.elapsed().as_millis()
                    ));
                    if prefix == "llm" {
                        if let Some(slots) = llama_slots(&http, &base).await {
                            let wanted = get(effective, "llm.concurrency")
                                .and_then(|text| text.parse::<u64>().ok())
                                .unwrap_or(4);
                            result
                                .details
                                .push(format!("Слотов у LLM-сервера: {slots}."));
                            if wanted > slots {
                                result.details.push(format!(
                                    "Внимание: параллельных запросов {wanted}, слотов {slots}. Лишние запросы будут ждать, ускорения не будет."
                                ));
                            }
                        }
                    }
                    result
                }
                Ok(response) => failed(format!(
                    "LLM не приняла запрос: {}",
                    status_text(response.status())
                )),
                Err(error) => failed(format!("LLM недоступна: {}", network_error(&error))),
            }
        }
        "ollama" => match http.get(format!("{base}/api/tags")).send().await {
            Ok(response) if response.status().is_success() => {
                let listing: Value = response.json().await.unwrap_or(Value::Null);
                let found = listing["models"].as_array().is_some_and(|models| {
                    models.iter().any(|item| {
                        item["name"].as_str().is_some_and(|name| {
                            name == model || name.starts_with(&format!("{model}:"))
                        })
                    })
                });
                if found {
                    done(format!("Ollama отвечает, модель {model} загружена."))
                } else {
                    failed(format!("Ollama отвечает, но модели {model} в списке нет."))
                }
            }
            Ok(response) => failed(format!(
                "Ollama не приняла запрос: {}",
                status_text(response.status())
            )),
            Err(error) => failed(format!("Ollama недоступна: {}", network_error(&error))),
        },
        other => {
            match http.get(&base).send().await {
                Ok(response) => {
                    let mut result = done(format!(
                        "Сервер отвечает (HTTP {}).",
                        response.status().as_u16()
                    ));
                    result.details.push(format!("Полная проверка для протокола {other} не выполняется: проверен только адрес."));
                    result
                }
                Err(error) => failed(format!("Сервер недоступен: {}", network_error(&error))),
            }
        }
    }
}

/// Slots of a llama.cpp server, from its `/props`.
async fn llama_slots(http: &reqwest::Client, base: &str) -> Option<u64> {
    let response = http
        .get(format!("{}/props", origin(base)))
        .send()
        .await
        .ok()?;
    if !response.status().is_success() {
        return None;
    }
    let props: Value = response.json().await.ok()?;
    props["total_slots"].as_u64()
}

async fn embedding(effective: &Effective) -> ProbeResult {
    let (Some(endpoint), Some(model)) = (
        get(effective, "embedding.url"),
        get(effective, "embedding.model"),
    ) else {
        return failed("Адрес и модель не заданы: векторы строит локальный хэш, проверять нечего.");
    };
    let kind = get(effective, "embedding.kind")
        .and_then(|text| crate::embed::EmbedKind::parse(&text))
        .unwrap_or_default();
    let configured_dim =
        get(effective, "embedding.dim").and_then(|text| text.parse::<usize>().ok());
    let config = crate::embed::EmbeddingConfig {
        endpoint,
        model,
        kind,
        timeout: Duration::from_secs(20),
        batch_size: 1,
        api_key: get(effective, "embedding.api_key"),
        dimensions: None,
    };
    let client = match crate::embed::EmbeddingClient::new(config) {
        Ok(client) => client,
        Err(error) => return failed(format!("настройки эмбеддингов не приняты: {error}")),
    };
    let started = Instant::now();
    match client.embed(&["проверка связи".to_string()]).await {
        Ok(vectors) => {
            let Some(dim) = vectors.first().map(Vec::len).filter(|dim| *dim > 0) else {
                return failed("Провайдер ответил без вектора.");
            };
            let mut result = done(format!(
                "Эмбеддинги работают: размерность {dim}, {} мс.",
                started.elapsed().as_millis()
            ));
            match configured_dim {
                Some(expected) if expected != dim => {
                    result.ok = false;
                    result.message = format!("Провайдер даёт векторы размерности {dim}, а в настройках указано {expected}: запись и поиск откажут.");
                }
                Some(_) => result
                    .details
                    .push("Размерность совпадает с настройкой.".into()),
                None => result.details.push(format!(
                    "Размерность в настройках не задана; сервер возьмёт {dim} из первого ответа."
                )),
            }
            result.details.push(
                "Размерность должна совпадать с векторами уже проиндексированных воркспейсов."
                    .into(),
            );
            result
        }
        Err(error) => failed(format!("Эмбеддинги недоступны: {error}")),
    }
}

async fn rerank(effective: &Effective) -> ProbeResult {
    let (Some(endpoint), Some(model)) =
        (get(effective, "rerank.url"), get(effective, "rerank.model"))
    else {
        return failed("Адрес и модель не заданы: реранжирования нет, проверять нечего.");
    };
    let config = crate::rerank::RerankConfig {
        endpoint,
        model,
        kind: get(effective, "rerank.kind")
            .and_then(|text| crate::rerank::RerankKind::parse(&text))
            .unwrap_or_default(),
        timeout: Duration::from_secs(20),
        api_key: get(effective, "rerank.api_key"),
        min_score: 0.0,
    };
    let reranker = match crate::rerank::Reranker::new(config) {
        Ok(reranker) => reranker,
        Err(error) => return failed(format!("настройки реранкера не приняты: {error}")),
    };
    let started = Instant::now();
    match reranker
        .rerank(
            "обсадные трубы",
            &["трубы стальные обсадные", "пиломатериалы хвойных пород"],
        )
        .await
    {
        Ok(scores) if scores.len() == 2 => {
            let mut result = done(format!(
                "Реранкер работает, {} мс.",
                started.elapsed().as_millis()
            ));
            result.details.push(format!(
                "Оценки пробной пары: {:.3} и {:.3}.",
                scores[0], scores[1]
            ));
            result
        }
        Ok(scores) => failed(format!(
            "Реранкер вернул {} оценок вместо двух.",
            scores.len()
        )),
        Err(error) => failed(format!("Реранкер недоступен: {error}")),
    }
}

/// Any answer at all from the address of a section counts as reachable.
async fn reach_section(
    prefix: &str,
    field: &str,
    effective: &Effective,
    what: &str,
) -> ProbeResult {
    let Some(url) = get(effective, &format!("{prefix}.{field}")) else {
        return failed("Адрес не задан: проверять нечего.");
    };
    reach(&url, what).await
}

async fn reach(url: &str, what: &str) -> ProbeResult {
    let Some(http) = client(Duration::from_secs(15)) else {
        return failed("не удалось создать HTTP-клиент");
    };
    let started = Instant::now();
    match http.get(url).send().await {
        Ok(response) => {
            let mut result = done(format!(
                "Адрес отвечает (HTTP {}), {} мс.",
                response.status().as_u16(),
                started.elapsed().as_millis()
            ));
            result.details.push(format!(
                "Проверена достижимость адреса ({what}); пробный запрос к модели не отправлялся."
            ));
            result
        }
        Err(error) => failed(format!("Адрес недоступен: {}", network_error(&error))),
    }
}

async fn parser(effective: &Effective) -> ProbeResult {
    let Some(url) = get(effective, "parser.url") else {
        return failed("Адрес не задан: загрузка PDF отвечает 415, проверять нечего.");
    };
    let health = format!("{}/health", url.trim_end_matches('/'));
    let result = reach(&health, "разборщик").await;
    if result.ok {
        result
    } else {
        reach(&url, "разборщик").await
    }
}

async fn vector(effective: &Effective) -> ProbeResult {
    let Some(url) = get(effective, "vector.url") else {
        return failed("Адрес Qdrant не задан: эмбеддинги лежат в файлах воркспейса.");
    };
    let Some(http) = client(Duration::from_secs(15)) else {
        return failed("не удалось создать HTTP-клиент");
    };
    let mut request = http.get(format!("{}/collections", url.trim_end_matches('/')));
    if let Some(key) = get(effective, "vector.api_key") {
        request = request.header("api-key", key);
    }
    let started = Instant::now();
    match request.send().await {
        Ok(response) if response.status().is_success() => {
            let body: Value = response.json().await.unwrap_or(Value::Null);
            let count = body["result"]["collections"].as_array().map_or(0, Vec::len);
            let mut result = done(format!(
                "Qdrant отвечает, коллекций: {count}, {} мс.",
                started.elapsed().as_millis()
            ));
            if get(effective, "vector.ann").as_deref() == Some("true") {
                result.details.push("Приблизительный поиск включён.".into());
            }
            result
        }
        Ok(response) => failed(format!(
            "Qdrant не приняла запрос: {}",
            status_text(response.status())
        )),
        Err(error) => failed(format!("Qdrant недоступен: {}", network_error(&error))),
    }
}

async fn graph(effective: &Effective) -> ProbeResult {
    let Some(url) = get(effective, "graph.url") else {
        return failed("Адрес графа не задан: граф лежит в файлах воркспейса.");
    };
    if url.starts_with("postgres://") || url.starts_with("postgresql://") {
        use sqlx::Connection;
        let started = Instant::now();
        return match sqlx::PgConnection::connect(&url).await {
            Ok(mut connection) => {
                let version: Result<String, _> = sqlx::query_scalar("SELECT version()")
                    .fetch_one(&mut connection)
                    .await;
                let mut result = done(format!(
                    "PostgreSQL отвечает, {} мс.",
                    started.elapsed().as_millis()
                ));
                if let Ok(version) = version {
                    result.details.push(version.chars().take(80).collect());
                }
                result
            }
            Err(error) => {
                // The message of the driver can name the host and the user, not the password.
                failed(format!(
                    "PostgreSQL недоступен: {}",
                    error.to_string().chars().take(160).collect::<String>()
                ))
            }
        };
    }
    reach(&url, "Neo4j").await
}

async fn ldap(effective: &Effective) -> ProbeResult {
    if get(effective, "ldap.url").is_none() {
        return failed("Адрес каталога не задан: вход через каталог выключен.");
    }
    let lookup = |name: &str| -> Option<String> {
        super::serversettings::SPECS
            .iter()
            .find(|spec| spec.env == name)
            .and_then(|spec| get(effective, spec.key))
    };
    let config = match super::ldap::LdapConfig::from_lookup(lookup) {
        Ok(Some(config)) => config,
        Ok(None) => return failed("Адрес каталога не задан."),
        Err(error) => return failed(format!("настройки каталога не приняты: {error}")),
    };
    match config.check().await {
        Ok(message) => done(message),
        Err(message) => failed(message),
    }
}
