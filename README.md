# Swagger RAG

> A question-answering service over a large internal OpenAPI surface, built on a custom OpenAPI-aware semantic chunker and a LangGraph ReAct retrieval agent — so an engineer can ask "which endpoint gives me a client's payment history?" instead of grepping 482 KB of generated JSON.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-ReAct_agent-1C3C3C?logo=langchain&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-text--embedding--3--large-412991?logo=openai&logoColor=white)
![Pinecone](https://img.shields.io/badge/Pinecone-3072--dim_index-000000?logo=pinecone&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-multi--stage-2496ED?logo=docker&logoColor=white)
![GitLab CI](https://img.shields.io/badge/GitLab_CI-manual_deploy-FC6D26?logo=gitlab&logoColor=white)

**Sole author / owner** · Aug 2025 (15 days, 16 commits) · ~4,950 LOC Python · 189 API paths → 258 indexed chunks

---

## TL;DR

- **Custom OpenAPI-aware document splitter** (562 LOC) turning a Swagger document into four semantically-typed chunk classes — `api_overview`, `tag_group`, `endpoint`, `schema` — instead of slicing it with a fixed-size text splitter. Seven modules → **258 chunks**: 7 overview, 34 tag-group, 201 endpoint, 16 schema.
- **Verified scale:** 189 paths / 199 operations / 16 component schemas / 34 tags, from 482 KB of OpenAPI 3.0.3. Average chunk 1,107 characters; only **2 of 199 operations** needed character-level sub-splitting.
- **Index-time LLM enrichment:** 201 `gpt-4o-mini` calls generate a business-language description prepended to each endpoint chunk — **219,938 of 285,554 total characters (77%)** of the embedded corpus. It exists to close the vocabulary gap between how engineers ask and how `springdoc` names things.
- Query time is a **LangGraph `create_react_agent`** with a single retriever tool (`k=8`) and a `MemorySaver` checkpointer keyed by session, so a multi-hop question ("what shape is the body endpoint X accepts?") costs a second retrieval rather than a wrong answer.
- Embeddings are **`text-embedding-3-large` at the full 3072 dimensions** — at 258 vectors the cost of the best model is negligible and the recall is not.
- Shipped as a **FastAPI service with 14 routes**, Pydantic-validated models, structured request-ID logging, a multi-stage Dockerfile, a fluent-bit sidecar and a two-stage GitLab CI deploy.
- **Honest scope:** a sharply-scoped internal service built in two weeks by one engineer, not a platform. Streaming is simulated, rate limiting is a stub, citations were never wired up, and there is no automated evaluation. All documented below rather than papered over.

## The Problem

Built at a Dubai-based home-services company operating a large in-house ERP and contact-centre stack.

The ERP backend is a Spring Boot estate split across seven deployable modules, each publishing a `springdoc`-generated OpenAPI 3.0.3 document. Together they describe 189 paths and 199 operations. Nobody had written them: they were generated from controller annotations, so a typical operation's `summary` was the Java method name (`getDocumentsUsingGET`), its tag was the Spring controller class name, and its description was frequently absent.

The cost was recurring and specific. An engineer or AI-agent author needing to call the ERP — "where do I fetch a client's active agreement?", "what does the intake endpoint expect in the body?" — could scroll a 482 KB JSON blob in Swagger UI, ask whoever last touched that module, or guess. The last one is expensive, because guessing wrong against a live ERP produces a support ticket rather than a compile error.

A prior spike had already tried the obvious thing: concatenate an entire module's source tree — 829 `.java` files, 6.43 MB, **1,389,865 tokens** — into one file, split it on `### ` boundaries into 586 chunks, embed with `ada-002` into a local DeepLake store, front it with a `RetrievalQA` chain. It answered code-convention questions well ("if a controller method has `@NoPermission`, is it public?") but was the wrong tool for "which endpoint do I call?" — the chunks were file-shaped, so a retrieval hit landed inside a service class three layers below the HTTP surface. That spike is what convinced me the unit of retrieval had to be **the operation, not the file**.

Constraints: one engineer, roughly two weeks, no budget to re-annotate seven Java repos, and a hard requirement that answers cite real paths — a RAG system that invents `/api/v2/clients/search` is worse than none, because it looks right.

## What I Built

Two halves meeting at a Pinecone index.

**The indexing half** (`index/`) fetches all seven OpenAPI documents over HTTP, runs each through `SwaggerDocumentSplitter` — a splitter I wrote that understands the OpenAPI object model — and produces typed, metadata-rich chunks. Each endpoint chunk then passes through `gpt-4o-mini` to synthesise a plain-English description of what the endpoint is *for*, prepended to the chunk before embedding. Results are embedded with `text-embedding-3-large` (3072-d) and upserted to Pinecone in batches of 50.

**The serving half** (`app/`) is an async FastAPI application. The retriever is wrapped as a LangChain tool and handed to a LangGraph `create_react_agent`, which reasons about whether it needs to retrieve, retrieves, and decides whether it can answer or needs another hop. A `MemorySaver` checkpointer threaded on session ID gives continuity; an in-process `SessionManager` keeps a parallel human-readable transcript with TTL eviction. Around that: API-key auth, CORS, request-ID logging middleware, a typed exception hierarchy mapped to HTTP codes, four health probes, and a Gradio UI.

## Architecture

```mermaid
flowchart LR
    subgraph Index["Index pipeline (offline)"]
        SRC["7 module OpenAPI docs<br/>(springdoc, 482 KB)"]
        SPL["SwaggerDocumentSplitter<br/>(4 chunk types)"]
        ENR["LLM enrichment<br/>(gpt-4o-mini x201)"]
        EMB["text-embedding-3-large<br/>(3072-d)"]
    end

    subgraph Serve["Serving (online)"]
        API["FastAPI<br/>(14 routes, async)"]
        AG["LangGraph ReAct agent"]
        TOOL["swagger_api_retriever<br/>(k=8)"]
        SESS["SessionManager + MemorySaver"]
    end

    PC[("Pinecone index<br/>258 vectors")]
    LLM["OpenAI chat model"]

    SRC --> SPL --> ENR --> EMB --> PC
    API --> AG
    AG <--> TOOL
    TOOL --> PC
    AG <--> LLM
    AG <--> SESS
```

| Component | Responsibility | Tech |
|---|---|---|
| `index/swagger_splitter.py` | OpenAPI-aware chunking into 4 typed classes, metadata enrichment, oversize fallback | Python, LangChain `Document` |
| `index/main.ipynb` | Fetch → split → enrich → batch-embed → upsert; writes `processing_stats.json` | Jupyter, `requests`, `langchain-openai` |
| `index/query_helper.py` | Metadata-filtered search helpers used for index validation | LangChain retrievers |
| `app/services/async_rag_service.py` | Agent construction, answer extraction, session-scoped invocation, dependency health | LangGraph, LangChain |
| `app/core/session_manager.py` | Thread-safe in-memory sessions, TTL eviction, LRU cap | stdlib `threading`, `asyncio` |
| `app/api/v1/endpoints/` | 13 routes across chat / sessions / health / info | FastAPI routers |
| `app/core/config.py` | Pydantic-settings config, lazy singletons for LLM / embeddings / Pinecone | `pydantic-settings` |
| `app/core/error_handlers.py` | 9-class exception hierarchy → 5 handlers → typed JSON envelopes | FastAPI handlers |
| `app/ui/gradio_ui.py` | Chat UI for non-engineers, deliberately free of business logic | Gradio |

## Tech Stack

| Layer | Technology | Note |
|---|---|---|
| Runtime | Python 3.11, FastAPI, Uvicorn | async; 4 workers in the production image |
| AI — generation | OpenAI chat (`gpt-4.1-mini` default, configurable) | `temperature=0`, 5 retries, 90 s timeout |
| AI — enrichment | `gpt-4o-mini`, `temperature=0.3`, `max_tokens=200` | index-time only, 201 calls |
| AI — embeddings | `text-embedding-3-large`, 3072 dimensions | chosen over `ada-002` and `3-small` |
| AI — orchestration | LangGraph `create_react_agent`, `MemorySaver` | single-tool ReAct loop |
| AI — retrieval | LangChain `create_retriever_tool`, `k=8` | metadata-filterable |
| Data | Pinecone (`swagger-api` index), 258 vectors | dense, cosine |
| Infra | Docker multi-stage, docker-compose, fluent-bit, Redis | Redis provisioned, not consumed |
| CI/CD | GitLab CI, 2 manual stages → shared Ansible script | `initial` and `deploy` |
| Ops | `loguru` + `python-json-logger`, request-ID middleware, `psutil` probes | JSON logs via fluentd driver |
| Testing | pytest, `pytest-asyncio`, `httpx` TestClient | 11 test functions |
| Frontend | Gradio | internal chat UI |

## Engineering Deep Dives

### 1. Why naive chunking destroys an OpenAPI document

An OpenAPI document is not prose — it is a tree where **meaning is positional**. The fact that `{"name": "agreementId", "required": true}` belongs to `GET /compliance/document/list` is expressed entirely by its position; nothing local says so.

Run `RecursiveCharacterTextSplitter(chunk_size=2000)` over it and you get chunks like:

```text
"required": true, "style": "form", "schema": {"type": "integer", "format":
"int64"}}], "responses": {"200": {"description": "OK", "content": {"*/*":
{"schema": {"type": "object"}}}}}, "security": [{"Authorization": []}]},
"/compliance/intake/attach-file/{workerId}": {"post": {"tags": ["intake-
```

Three failures compound: a parameter orphaned from its operation, an operation split across a chunk boundary, and an `operationId` truncated mid-token — which a model will complete plausibly and wrongly. No chunk size fixes this; the splitter simply has no model of what the document *is*.

Mine walks the OpenAPI object model and emits one chunk per semantic unit:

```python
def split_document(self, spec: dict) -> list[Chunk]:
    ctx = self._global_context(spec)          # info, servers, securitySchemes
    chunks = [self._overview_chunk(spec, ctx)]
    chunks += self._tag_chunks(spec, ctx)     # one per tag, lists its operations
    chunks += self._endpoint_chunks(spec, ctx)  # one per path + method
    chunks += self._schema_chunks(spec, ctx)  # one per components.schemas entry
    return chunks
```

*Illustrative — simplified from the production implementation.*

Measured outcome: 258 chunks at **1,107 characters average**, with only **2 of 199 operations** exceeding the 2,000-character ceiling. The semantic boundaries, not the ceiling, determine chunk size — which is the design working as intended.

Full treatment → **[docs/01 — OpenAPI-aware semantic chunking](./docs/01-openapi-aware-semantic-chunking.md)**

### 2. The `$ref` decision: resolve at query time, not index time

An operation's body is usually a pointer: `{"$ref": "#/components/schemas/AttachFileDto"}`. The textbook answer is to inline every `$ref` before chunking, with cycle detection.

I measured the corpus before building that machinery: **30 of the 198 operations in the analysed spec snapshot reference a schema at all**, they reference **16 distinct schemas**, and **zero of those 16 contain a nested `$ref`**. There were no cycles to detect. Inlining would have bloated 15% of chunks to solve a problem that provably did not exist here.

So the splitter emits the pointer *by name* — `**Schema**: AttachFileDto` — always emits a standalone schema chunk carrying that DTO's properties, types, enums and required fields, and lets the ReAct agent resolve the link at query time with a second retrieval.

The trade-off is real: an extra hop on body-shape questions, and failure if the second retrieval misses. What it buys is chunks that stay near 1,100 characters. **On a corpus with deep, mutually-recursive DTOs I'd have made the opposite call** — the lesson isn't "don't inline refs", it's *measure the reference topology before you build the resolver*. Analysis and the hybrid I'd build today: [docs/01](./docs/01-openapi-aware-semantic-chunking.md#the-ref-decision).

### 3. Closing the vocabulary gap with index-time LLM enrichment

The hardest retrieval problem wasn't structural, it was lexical. The spec says:

```text
GET /payouts/worker/getAdditionalCompensationInfo
Summary: getAdditionalCompensationInfoUsingGET
Controller: compensation-controller
```

The engineer asks: *"how do I look up someone's allowances?"* Those embed nowhere near each other, because the spec contains no natural-language purpose — only Java identifiers.

Rather than re-annotate seven repos, I generated the missing prose at index time:

```python
desc = llm.invoke(ENRICH_PROMPT.format(
    method=method, path=path, summary=op.get("summary", ""),
    operation_id=op.get("operationId", ""), tags=op.get("tags", []),
    params=summarise_params(op.get("parameters", [])[:5]),
))
doc.page_content = f"**AI-Enhanced Description**: {desc.content}\n\n{doc.page_content}"
doc.metadata["synthetic_description"] = desc.content
doc.metadata["enhanced"] = True
```

*Illustrative — simplified from the production implementation.*

All 201 endpoint chunks were enriched. The generated prose is **219,938 of 285,554 characters — 77%** of what gets embedded. Three-quarters of the corpus is text that did not exist in the source spec.

That is the highest-leverage decision in the system and also its largest correctness risk: a wrong description makes an endpoint findable under the wrong question. Two mitigations — the description is stored separately in metadata so it is auditable and regenerable, and **the raw spec facts stay verbatim beneath it**, so enrichment improves *findability* but is never the source of an answer's *details*.

### 4. The ReAct loop and multi-hop questions

Query time is not a `RetrievalQA` chain — it is a ReAct agent with exactly one tool:

```python
retriever_tool = create_retriever_tool(
    vector_store.as_retriever(search_kwargs={"k": 8}),
    name="swagger_api_retriever",
    description="Retrieve relevant Swagger API documentation chunks "
                "to answer user questions about the API",
)
agent = create_react_agent(llm, [retriever_tool], checkpointer=MemorySaver())
```

*Illustrative — simplified from the production implementation.*

A one-shot chain retrieves once and answers from whatever it got; if the top-8 lacked the schema body, it invents one. The agent can notice the gap and go back. The stopping condition is the standard ReAct terminal state, which means **"I couldn't find that" is reachable** rather than a forced hallucination — for a corpus of 189 paths where users ask about things that don't exist, that matters.

```mermaid
sequenceDiagram
    participant U as Client
    participant A as "FastAPI /chat/ask"
    participant G as "LangGraph ReAct agent"
    participant R as "swagger_api_retriever (k=8)"
    participant P as Pinecone

    U->>A: "What body does the file-attach endpoint take?"
    A->>G: "invoke(messages, thread_id=session)"
    G->>R: "retrieve: attach file intake endpoint"
    R->>P: similarity search
    P-->>R: "8 chunks (endpoint chunk names AttachFileDto)"
    R-->>G: chunks
    G->>R: "retrieve: AttachFileDto schema"
    R->>P: similarity search
    P-->>G: "schema chunk with properties"
    G-->>A: "final answer: path, method, body fields"
    A-->>U: "AnswerResponse + session_id + timings"
```

The `MemorySaver` checkpointer keyed on `thread_id = session_id` means a follow-up ("and what does it return?") re-enters the graph with the prior turn's observations already in state — no re-retrieval.

Full state schema, tool contract and stopping analysis → **[docs/02 — LangGraph ReAct retrieval agent](./docs/02-langgraph-react-retrieval-agent.md)**

### 5. Choosing `text-embedding-3-large` at full dimensionality

| Model | Dims | Rel. cost | Verdict |
|---|---|---|---|
| `text-embedding-ada-002` | 1536 | 1.0× | Used in the earlier spike. Superseded; weaker retrieval, no dimension control. |
| `text-embedding-3-small` | 1536 | 0.5× | Cheapest — the right pick at scale, not at this one. |
| **`text-embedding-3-large`** | **3072** | **6.5×** | **Chosen.** Best available recall; `dimensions` param leaves a shrink path. |

The corpus is ~71,388 estimated tokens. A full re-index costs a fraction of a cent and is **dwarfed by the 201 `gpt-4o-mini` enrichment calls in the same pipeline**. When the absolute price of the best model rounds to nothing, choosing cheaper trades recall for a rounding error. I set `dimensions=3072` explicitly rather than defaulting, so the value is visible in config and the door to shrinking stays open if the corpus grows by orders of magnitude.

### 6. Serving-layer failure modes worth naming

**Agent response shape drift.** `create_react_agent` returns a state dict whose last message is often a tool call with empty `content` — so `messages[-1].content` silently returns `""` with a 200 status. The extractor walks the list *in reverse* for the last AI message with non-empty content, then falls through dict access, attribute access and stringification. Across LangChain/LangGraph versions this call site has returned objects, dicts and bare strings; the defensiveness is dependency-drift insurance.

**Blocking the event loop.** `agent.invoke()` is synchronous and multi-second. It runs via `run_in_executor` so one request doesn't stall every concurrent one.

**Container write permissions.** Five of sixteen commits are one bug class: the container ran non-root, the app tried to write `app.log` into `/app`, and startup died — compounded by a `PYTHONPATH` mismatch surfacing as `No module named 'app'`. Fixed with `PYTHONPATH=/app` and routing logs to the fluentd driver instead of a file. Unglamorous, and exactly what separates "runs locally" from "runs in the cluster".

### 7. Deployment

Multi-stage image (`base` with a `HEALTHCHECK` curling `/api/v1/health`, `development` adding pytest, `production` setting `DEBUG=false` and running Uvicorn with `--workers 4`). Compose adds a fluent-bit sidecar and a health-gated Redis. GitLab CI has two manual stages delegating to a shared Ansible script keyed by project name, so no environment-specific deploy logic lives in the repo.

The honest note on `--workers 4`: sessions and the checkpointer are **both in-process**, so a follow-up can land on a worker that never saw the session. Redis is already in the compose file for exactly this reason and was never wired up. Detail in [ARCHITECTURE §2](./ARCHITECTURE.md#2-container--service-view).

## Results & Impact

| Metric | Value | How measured |
|---|---|---|
| OpenAPI modules indexed | 7 | `processing_stats.json` |
| Paths / HTTP operations | 189 / 199 | pipeline run output |
| Component schemas / tags | 16 / 34 | stats + spec parse |
| Total chunks indexed | **258** (0 upsert failures) | pipeline output |
| Chunk type split | 7 overview · 34 tag · 201 endpoint · 16 schema | `processing_stats.json` |
| Average chunk size | 1,107 characters | pipeline output |
| Total indexed corpus | 285,554 chars (~71,388 est. tokens) | pipeline output |
| LLM-generated share | 219,938 chars (**77%**) | pipeline output |
| Operations needing sub-splitting | **2 of 199** | pipeline output |
| Operations carrying a `$ref` | 30 of 198 (spec snapshot) · 16 distinct · **0 cyclic** | direct spec analysis |
| Embedding / retriever | `text-embedding-3-large` 3072-d · `k=8` | config |
| Upsert batching | 6 × 50 | pipeline output |
| FastAPI routes | 14 (13 router + root) | route enumeration |
| Python LOC | 4,949 across 23 modules (app 3,475 · index 1,281 · tests 116 · entry 77) | `wc -l` |
| Tests | 11 functions (10 asserting, 1 placeholder) | `tests/test_api.py` |
| Commits / span / authorship | 16 · 2025-08-07 → 2025-08-21 · 12 mine (75%) | `git log` |

**What I cannot claim.** There is no automated evaluation harness, so I have no retrieval precision/recall figure, no answer-accuracy score and no latency distribution. Validation was manual: representative queries run against the live index with retrieved chunks inspected alongside each answer. No adoption or time-saved metric exists either — the service was deployed and used internally, but nobody instrumented it. Any number not in the table above should be read as absent, not implied.

## What I'd Do Differently

1. **Move sessions and the checkpointer to Redis before ever setting `--workers 4`.** Redis is provisioned in compose and unused; `SessionManager` and `MemorySaver` are both process-local. This is a latent correctness bug the moment the service scales past one worker, and the dependency was already there. First thing I'd fix.

2. **Build the evaluation harness before the third feature, not after the deploy.** `create_query_examples()` holds seven representative queries already labelled with their expected retrieval type — a golden set waiting to happen that I never built. The right shape is cheap: 30–50 questions each labelled with the path or schema name that *must* appear in the top-k, run as a pytest suite failing CI on recall regression. Without it I can't tell whether enrichment helped or whether I just believe it did — and since enrichment is 77% of the embedded corpus, that's the one measurement I most regret not having.

3. **Wire up real citations.** `AnswerResponse` has a `sources` field; `_extract_sources()` returns `None`. Every chunk already carries `endpoint_path`, `http_method`, `module` and `source_url`. Returning that would let a caller verify a path exists before calling it — for a system whose worst failure is a plausible invented endpoint, arguably more valuable than the prose.

4. **Make the streaming endpoint stream.** `/chat/ask/stream` computes the full answer, then re-emits it in 50-character slices with `asyncio.sleep(0.1)` between them. Same latency to first useful content, plus artificial delay — strictly worse than the plain endpoint. Either stream from the LangGraph event stream or remove it.

5. **Commit the indexing pipeline, and give the splitter real tests.** `.gitignore` excludes `index/` and `*.ipynb`, so the chunker — the most valuable, least reproducible part — lives only in a working tree. Related: `index/test_swagger_splitter.py` is named like a test suite and has zero assertions; it prints chunk statistics, and `pytest.ini` scopes `testpaths` to `tests/` so it never runs. The invariants are cheap: chunk count equals `1 + tags_with_ops + operations + schemas`, every endpoint chunk has a non-empty path and method, no chunk exceeds the ceiling, every emitted `$ref` name has a matching schema chunk. Also: cap tag-group and schema chunks, which the oversize fallback currently ignores.

## My Role

I designed and built this end to end, alone. Of 16 commits on the main branch, **12 are mine (75%)**; the other four are a teammate's edits to the README and `docker-compose.yml`. The initial commit — 38 files, 4,228 insertions — is the whole system: splitter, enrichment pipeline, FastAPI application, Gradio UI, tests, Dockerfile and CI config. The following two weeks are almost entirely production hardening: config validation for injected environment variables, container filesystem permissions, `PYTHONPATH` resolution, log routing, and pinning the production environment.

That commit shape deserves candour. This was a fast build — roughly two weeks elapsed, most of the design in one push, the tail being deployment reality. It is not a system that evolved over quarters and doesn't pretend to be. What it is: a well-scoped internal service where the interesting engineering concentrates in two decisions — writing a splitter that understands the document format instead of reaching for a generic one, and letting an agent resolve schema pointers at query time instead of inlining them at index time.

Everything specific to the employer — hostnames, module names, endpoint paths and proprietary schema names — has been replaced with invented equivalents throughout this repository. Every count, size and ratio is exact and was measured from the source.

---

📐 [Architecture deep-dive](./ARCHITECTURE.md)

**Engineering deep dives**
1. [OpenAPI-aware semantic chunking](./docs/01-openapi-aware-semantic-chunking.md)
2. [LangGraph ReAct retrieval agent](./docs/02-langgraph-react-retrieval-agent.md)
3. [Indexing pipeline and refresh](./docs/03-indexing-pipeline-and-refresh.md)
