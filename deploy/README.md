# Локальный запуск RustRAG в Docker

Образ собирается **из релизного артефакта**, а не из исходников: `deploy/Dockerfile`
скачивает `rustrag_0.62.0_amd64.deb` из GitHub Release `v0.62.0`, проверяет
SHA-256 и устанавливает пакет в `debian:bookworm-slim`.

## Состав

| Компонент | Где работает | Адрес |
|---|---|---|
| RustRAG | контейнер `rustrag` | `http://127.0.0.1:18080` |
| LLM Gemma 4 E4B | `sdrag-real-models-llm-1` (llama.cpp) | `http://llm:8080/v1` внутри сети моделей |
| FRIDA-Embeddings-V2-2B | `sdrag-real-models-embed-1` | `http://embed:8000/v1` |
| Qdrant | уже запущенный экземпляр на хосте | `http://host.docker.internal:6333` |

RustRAG подключается к сети `sdrag-real-models_default`, поэтому имена `llm` и
`embed` резолвятся напрямую. Qdrant доступен через `host.docker.internal`.

## Запуск

```powershell
cd D:\_git_work\RAG_0002\rustrag
docker compose -f deploy/compose.yml up -d --build
docker compose -f deploy/compose.yml ps
```

Проверка:

```powershell
curl.exe http://127.0.0.1:18080/health
```

В ответе `configuration` должны быть:

- `embedding_binding`: `openai`
- `embedding_model`: `frida-v2-2b`
- `llm_model`: `gemma-4-e4b`
- `vector_storage`: `SDRV` (векторы живут в Qdrant, коллекция `rustrag_docs`)

## Индексация и запрос

```powershell
# Текст: тело запроса пишем в UTF-8-файл, чтобы не зависеть от кодировки консоли
$body = @{
  text = "Арендатор обязан своевременно вносить арендную плату."
  file_source = "rent.txt"
} | ConvertTo-Json -Compress
[IO.File]::WriteAllText("$PWD\ingest.json", $body, (New-Object Text.UTF8Encoding($false)))
curl.exe -s -X POST http://127.0.0.1:18080/documents/text -H "Content-Type: application/json" --data-binary "@$PWD\ingest.json"

# Файл
curl.exe -s -X POST http://127.0.0.1:18080/documents/upload -F "file=@D:\docs\rent.txt"

# Статус обработки (track_id из ответа выше)
$track = "track-..."
curl.exe -s "http://127.0.0.1:18080/documents/track_status/$track"

# Вопрос
$body = @{ query = "Кто обязан вносить арендную плату?"; mode = "mix" } | ConvertTo-Json -Compress
[IO.File]::WriteAllText("$PWD\query.json", $body, (New-Object Text.UTF8Encoding($false)))
curl.exe -s -X POST http://127.0.0.1:18080/query -H "Content-Type: application/json" --data-binary "@$PWD\query.json"
```

Документы обрабатываются в фоне; при настроенном LLM извлекаются сущности и
связи, а чанки, сущности и связи эмбеддятся через FRIDA. Векторы сохраняются в
Qdrant, остальные записи — в томе `rustrag-workspaces`.

## Переопределение адресов

```powershell
$env:RUSTRAG_QDRANT_URL = "http://qdrant:6333"
$env:RUSTRAG_EMBEDDING_URL = "http://host.docker.internal:18082/v1"
$env:RUSTRAG_LLM_BASE_URL = "http://host.docker.internal:18081/v1"
$env:RUSTRAG_MODELS_NETWORK = "sdrag-real-models_default"
docker compose -f deploy/compose.yml up -d
```

Если контейнеры моделей пересоздавались под другим именем проекта, укажите
актуальную сеть в `RUSTRAG_MODELS_NETWORK` или переключитесь на
`host.docker.internal`.

## Обслуживание

```powershell
docker compose -f deploy/compose.yml logs -f rustrag
docker compose -f deploy/compose.yml down          # сохраняет том
docker compose -f deploy/compose.yml down -v       # удаляет воркспейсы
```

Коллекции Qdrant можно посмотреть так:

```powershell
curl.exe http://127.0.0.1:6333/collections
```
