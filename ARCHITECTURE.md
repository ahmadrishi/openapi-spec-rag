# Architecture — Swagger RAG

System design for a retrieval service over a multi-module OpenAPI surface. Built at a Dubai-based home-services company operating a large in-house ERP and contact-centre stack.

Module names, endpoint paths, hostnames and proprietary schema names in this document are invented. Counts, sizes and configuration values are exact.

---

## 1. System context

```mermaid
flowchart TD
    ENG["Backend engineers<br/>and AI-agent authors"]
    UI["Gradio chat UI"]
    SYS["Swagger RAG service<br/>(FastAPI, this system)"]
    ERP["ERP module gateway<br/>7 springdoc OpenAPI documents"]
    OAI["OpenAI API<br/>chat + embeddings"]
    PC["Pinecone<br/>managed vector index"]
    LOG["fluent-bit to central log sink"]

    ENG -->|"HTTPS + API key"| SYS
    ENG --> UI --> SYS
    SYS -->|"reads specs at index time"| ERP
    SYS -->|"embeddings + completions"| OAI
    SYS -->|"similarity search"| PC
    SYS -->|"JSON logs via fluentd driver"| LOG
```

The service is read-only with respect to the ERP: it consumes the generated OpenAPI documents and never calls a business endpoint. That boundary matters — it means the worst outcome of a wrong answer is a human calling the wrong endpoint themselves, not the RAG system mutating ERP state.

## 2. Container / service view

```mermaid
flowchart LR
    subgraph Compose["docker-compose network"]
        API["swagger-rag-api<br/>Uvicorn, 4 workers"]
        FB["fluentbit sidecar<br/>ports 24224"]
        RD["redis:7-alpine<br/>provisioned, not consumed"]
    end

    subgraph InProcess["Inside each API worker"]
        RT["FastAPI routers<br/>chat / sessions / health / info"]
        MW["LoggingMiddleware<br/>request-ID injection"]
        SVC["AsyncRAGService"]
        AGT["LangGraph ReAct agent"]
        MEM["MemorySaver checkpointer"]
        SM["SessionManager<br/>dict + Lock + TTL"]
    end

    EXT1["OpenAI"]
    EXT2["Pinecone"]

    API --> MW --> RT --> SVC
    SVC --> AGT --> MEM
    SVC --> SM
    AGT --> EXT1
    AGT --> EXT2
    API -->|"log driver"| FB
    API -.->|"planned"| RD
```

Everything in `InProcess` is per-worker state. That is the central architectural weakness and it is documented rather than hidden: with `--workers 4` and no sticky routing, `MemorySaver` and `SessionManager` are not shared. Redis exists in the topology for precisely this reason and was not connected before the project's active phase ended.

## 3. Data model

There is no relational database. The system's data model is (a) the chunk/metadata schema written into Pinecone and (b) the in-memory session structures.

### 3.1 Chunk entities in the vector index

258 vectors, one per chunk, each 3072-dimensional.

| Chunk type | Count | Grain | Distinguishing metadata |
|---|---|---|---|
| `api_overview` | 7 | one per module | `api_title`, `api_version` |
| `tag_group` | 34 | one per tag with operations | `tag_name`, `endpoint_count`, `endpoints[]` |
| `endpoint` | 201 | one per path + method (plus sub-chunks) | `endpoint_path`, `http_method`, `operation_id`, `tags[]`, `synthetic_description`, `enhanced`, `chunk_index`, `total_chunks` |
| `schema` | 16 | one per `components.schemas` entry | `schema_name`, `schema_type`, `properties[]`, `required_fields[]` |

Common to every chunk: `chunk_type`, `source_type`, `module`, `source_url`, `processed_at`, `api_title`, `api_version`, and the chunk text itself.

```mermaid
erDiagram
    MODULE ||--|| OVERVIEW_CHUNK : "summarised by"
    MODULE ||--o{ TAG_CHUNK : contains
    MODULE ||--o{ ENDPOINT_CHUNK : contains
    MODULE ||--o{ SCHEMA_CHUNK : contains
    TAG_CHUNK ||--o{ ENDPOINT_CHUNK : "lists (by path+method)"
    ENDPOINT_CHUNK }o--o| SCHEMA_CHUNK : "references by name"

    MODULE {
        string module_slug
        string source_url
        string api_version
    }
    ENDPOINT_CHUNK {
        string endpoint_path
        string http_method
        string operation_id
        string synthetic_description
        bool   enhanced
        int    chunk_index
    }
    SCHEMA_CHUNK {
        string schema_name
        string schema_type
        list   properties
        list   required_fields
    }
```

The `ENDPOINT_CHUNK }o--o| SCHEMA_CHUNK` relationship is the important one: it is **soft**, expressed as a schema name in the endpoint chunk's text rather than a resolved pointer. The agent traverses it at query time. See [docs/01](./docs/01-openapi-aware-semantic-chunking.md).

### 3.2 Session entities (in-memory)

| Entity | Fields | Bounds |
|---|---|---|
| `Session` | `session_id`, `created_at`, `last_activity`, `messages[]`, `metadata` | — |
| `ConversationMessage` | `role`, `content`, `timestamp`, `metadata` | `MAX_CONVERSATION_HISTORY = 50` |
| `SessionManager` | `dict[str, Session]` guarded by `threading.Lock` | `max_sessions = 1000`, `session_timeout = 3600 s` |

Eviction is two-layered: an `asyncio` task sweeps expired sessions every 300 seconds, and if the map hits 1,000 entries a new session evicts the least-recently-active one synchronously.

Note the deliberate duplication: LangGraph's `MemorySaver` holds the *agent's* message state (including tool calls and observations) keyed by `thread_id`, while `SessionManager` holds a *human-readable* transcript for the `/sessions/{id}/history` endpoint. They are separate stores serving separate consumers.

## 4. Key runtime flows

### 4.1 Single-hop question

```mermaid
sequenceDiagram
    participant C as Client
    participant M as LoggingMiddleware
    participant H as "POST /api/v1/chat/ask"
    participant S as AsyncRAGService
    participant SM as SessionManager
    participant G as ReAct agent
    participant P as Pinecone

    C->>M: "question + optional session_id"
    M->>M: "attach request_id, start timer"
    M->>H: forward
    H->>S: "answer_question(...)"
    S->>SM: get_or_create_session
    S->>SM: "add_message(user)"
    S->>G: "run_in_executor(invoke, thread_id)"
    G->>P: "retrieve k=8"
    P-->>G: chunks
    G-->>S: "state with messages"
    S->>S: "extract last AI message with content"
    S->>SM: "add_message(assistant)"
    S-->>H: "answer + metadata"
    H-->>C: "AnswerResponse (status, request_id, timings)"
```

`run_in_executor` is load-bearing: `agent.invoke()` is synchronous and multi-second, so running it inline would block the event loop for all concurrent requests.

### 4.2 Multi-hop question resolving a schema pointer

```mermaid
sequenceDiagram
    participant G as ReAct agent
    participant T as swagger_api_retriever
    participant P as Pinecone

    Note over G: "Q: what body does the file-attach endpoint take?"
    G->>T: "retrieve: attach file intake endpoint"
    T->>P: similarity search
    P-->>G: "endpoint chunk says Schema: AttachFileDto"
    Note over G: "schema body absent from context"
    G->>T: "retrieve: AttachFileDto"
    T->>P: similarity search
    P-->>G: "schema chunk: properties, types, required"
    Note over G: "sufficient context, no tool call"
    G-->>G: "emit final answer"
```

### 4.3 Index build

```mermaid
sequenceDiagram
    participant N as "Index pipeline"
    participant E as "ERP gateway"
    participant SP as SwaggerDocumentSplitter
    participant L as "gpt-4o-mini"
    participant EM as "text-embedding-3-large"
    participant P as Pinecone

    loop "7 modules"
        N->>E: "GET /<module>/v3/api-docs"
        E-->>N: "OpenAPI 3.0.3 JSON"
        N->>SP: split_documents
        SP-->>N: "typed chunks + metadata"
        loop "each endpoint chunk (201 total)"
            N->>L: "synthesise business description"
            L-->>N: "1-2 sentences"
            N->>N: "prepend to chunk, tag enhanced=true"
        end
    end
    loop "6 batches of 50"
        N->>EM: embed batch
        EM-->>N: "3072-d vectors"
        N->>P: add_documents
    end
    N->>N: "write processing_stats.json"
```

Batching at 50 is a rate-limit accommodation, not a throughput optimisation. Each batch is independently try/except'd so one failure doesn't abort the run; the observed run indexed all 258 with zero failures.

## 5. State machine — agent turn

```mermaid
stateDiagram-v2
    [*] --> Reasoning: "user message enters graph"
    Reasoning --> Retrieving: "model emits tool call"
    Retrieving --> Reasoning: "observation appended to state"
    Reasoning --> Answering: "model emits content, no tool call"
    Answering --> Checkpointed: "MemorySaver persists thread state"
    Checkpointed --> [*]
    Reasoning --> Failed: "LLM or Pinecone error after 5 retries"
    Failed --> [*]: "RAGServiceError to 500"
```

The `Reasoning → Answering` transition is the stopping condition, and it is the standard ReAct terminal state: no explicit hop cap is configured, so the loop is bounded by the model's own judgement plus LangGraph's default recursion limit. That is a real risk — a pathological question could burn several turns — and an explicit cap is the obvious hardening. The upside of not forcing an answer is that "I could not find an endpoint for that" is a reachable terminal state, which for this system is a *correct* answer far more often than a fabricated path is.

## 6. Cross-cutting concerns

| Concern | Implementation | Honest status |
|---|---|---|
| **Auth** | `HTTPBearer` against `ALLOWED_API_KEYS`; empty list disables auth with a logged warning | Works. Keys are compared with `in` on a list — constant-time comparison would be better. |
| **Secrets** | Pydantic-settings from environment / `.env`; OpenAI, Pinecone and `SECRET_KEY` are required fields that fail startup if absent | Credentials supplied via env at deploy time; nothing in the image. |
| **Config validation** | `extra = "allow"` plus field validators that parse comma-separated env strings into lists (CORS origins, methods, headers, API keys) | `extra = "allow"` was added to unblock a deploy where the host injected unrelated env vars — pragmatic, but it means typos in variable names fail silently. |
| **Idempotency** | Not applicable to reads. Index upserts are idempotent per document ID by Pinecone semantics. | — |
| **Retries** | 5 retries with a 90 s timeout on both the chat model and the embeddings client | Applied at the client layer, so agent-level retries compound. |
| **Observability** | `loguru` + `python-json-logger`; `LoggingMiddleware` injects/propagates `X-Request-ID`; logs shipped via the Docker `fluentd` driver to a fluent-bit sidecar | Structured and correlatable. No metrics endpoint, no tracing. |
| **Health** | 4 probes: basic, detailed (actively pings OpenAI and Pinecone and reports `total_vector_count`), Kubernetes readiness, Kubernetes liveness; `psutil` for disk/system | The detailed probe is a `POST` — unconventional, and it costs a real LLM call, so it must not be wired to an automated liveness check. |
| **Rate limiting** | `slowapi` is a declared dependency and `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_PERIOD` are configured, but `rate_limit_check()` only logs — the enforcement body is a `TODO` | **Not implemented.** The README of the source repo claimed it; it does not exist. |
| **Error handling** | 9-class exception hierarchy (`SwaggerRAGException` + 8 subclasses) mapped by 5 registered handlers to typed JSON envelopes with request IDs | Genuinely good. Validation errors return field-level detail; the catch-all handler prevents stack traces leaking. |
| **Cost control** | `temperature=0`, `k=8`, enrichment capped at `max_tokens=200` and first-5 parameters, index-time enrichment done once rather than per query | No per-key spend cap or budget alerting. |
| **Citations** | `AnswerResponse.sources` exists in the schema; `_extract_sources()` returns `None` | **Scaffolded, never finished.** The metadata to populate it is present on every chunk. |

### Failure modes and recovery

| Failure | Behaviour | Recovery |
|---|---|---|
| Pinecone unreachable | Retriever tool raises; agent turn fails | `RAGServiceError` → HTTP 500; detailed health probe reports `pinecone: unhealthy` |
| OpenAI rate limit / timeout | 5 client-level retries, then raise | Same path; readiness probe flips |
| Retrieval returns nothing relevant | Agent emits a "not found in the documentation" answer | Correct terminal state, not an error |
| Agent returns an unexpected response shape | Reverse-walk extractor falls through dict access → attribute access → `str()` → generic apology | Never crashes the request |
| Session evicted mid-conversation (TTL or 1,000-session cap) | Next request creates a fresh session | Client sees loss of context, not an error |
| Request lands on a different worker | Session and checkpoint absent | **Unhandled.** The Redis migration fixes this. |

## 7. Deployment topology

Single environment (production), deployed from GitLab CI.

**Image.** Multi-stage `python:3.11-slim`. The `base` stage installs `build-essential` and `curl`, sets `PYTHONDONTWRITEBYTECODE`, `PYTHONUNBUFFERED`, `PYTHONHASHSEED=random` and `PYTHONPATH=/app`, and declares a `HEALTHCHECK` that curls `/api/v1/health` every 30 s. `development` adds pytest and friends. `production` sets `DEBUG=false`, `LOG_LEVEL=INFO` and runs `uvicorn app.main:app --workers 4`.

**Compose.** Three services. The API container declares `logging.driver: fluentd` pointing at the fluent-bit sidecar and a health-gated `depends_on` for both fluentbit and Redis, so it will not start until Redis passes `redis-cli ping` — even though the application never opens a Redis connection.

**CI/CD.** Two stages, both `when: manual`, running on an Ansible-tagged runner. `initial` bootstraps with `--is-initial`; `deploy` is the steady-state path. Both invoke a shared deployment script keyed by `$CI_PROJECT_NAME`, so the repo carries no environment-specific deployment logic — a good separation that keeps infrastructure changes out of application PRs.

**Scaling behaviour.** Vertical only, via `--workers`. Retrieval is served by managed Pinecone and scales independently. The binding constraint on adding workers is the in-process session state described in §2, not compute.

**Index refresh.** Manual. The pipeline is a notebook, run by hand when the specs change. See [docs/03](./docs/03-indexing-pipeline-and-refresh.md) for the drift this causes and the automation design.

## 8. Design decisions log

| Decision | Alternatives considered | Why this one | Trade-off accepted |
|---|---|---|---|
| Custom OpenAPI-aware splitter | `RecursiveCharacterTextSplitter`; LangChain's `JSONLoader`; one chunk per module | The unit of retrieval must be the unit of the question — an operation. Generic splitters cut through operation boundaries and orphan parameters. Measured result: 1,107-char average chunks, only 2 of 199 operations needing fallback. | 562 LOC to write and maintain; couples the pipeline to the OpenAPI object model. |
| Reference schemas by name; resolve at query time | Inline all `$ref`s at index time with cycle detection | Measured the corpus first: 30/199 operations carry a `$ref`, 16 distinct schemas, **zero nested or cyclic refs**. Inlining would have bloated 15% of chunks and solved a problem that did not exist here. | Costs an extra agent hop on body-shape questions; fails if the second retrieval misses. Would be the wrong call on a deeply-nested corpus. |
| Index-time LLM enrichment | Live query expansion; hybrid BM25 + dense; re-annotating the Java sources | The spec's natural-language content was effectively zero — summaries were Java method names. Enrichment moves that cost offline and pays it once. 77% of the embedded corpus is generated prose. | A wrong description makes an endpoint findable under the wrong question. Mitigated by keeping raw spec facts verbatim beneath it and storing the description separately in metadata for audit. |
| LangGraph ReAct agent | `RetrievalQA` "stuff" chain (used in the earlier prototype); a hand-rolled two-pass retriever | A one-shot chain cannot recover from a top-k that missed the schema chunk; it answers anyway. The agent can notice and retrieve again, and can terminate with "not found". | Non-deterministic hop count and latency; no explicit hop cap configured. |
| `text-embedding-3-large` @ 3072-d | `ada-002` (prior spike); `3-small`; `3-large` reduced to 1024-d | Corpus is ~71K tokens. The absolute cost of the best model is negligible; choosing a cheaper one trades recall for a rounding error. `dimensions` param leaves a documented shrink path. | ~6.5× the embedding cost of `3-small` on a base that is trivially small. |
| Pinecone managed index | pgvector; Chroma; DeepLake (used in the prior spike) | Zero operational surface for 258 vectors, metadata filtering out of the box, and the team was already using it. The prior local-DeepLake spike required managing dataset files in-repo. | Vendor dependency and a network hop on every retrieval. |
| Two session stores (`MemorySaver` + `SessionManager`) | Single store; derive the transcript from checkpointer state | They serve different consumers: the checkpointer holds tool calls and observations the agent needs; the manager holds a clean transcript the `/history` API returns. Deriving one from the other means filtering tool noise on every read. | Duplicate state to keep consistent; both are in-process, so both need the same Redis migration. |
| In-memory sessions | Redis from day one | Faster to ship; correct for a single worker. | **Wrong at `--workers 4`.** Redis is already provisioned; this is the first thing to fix. |
| Simulated streaming | Real token streaming from the LangGraph event stream; no streaming endpoint | Shipped the SSE contract early so clients could integrate against a stable interface. | Delivers the *shape* of streaming with worse latency than the plain endpoint. Should be finished or removed. |

---

📖 [Case study](./README.md)
