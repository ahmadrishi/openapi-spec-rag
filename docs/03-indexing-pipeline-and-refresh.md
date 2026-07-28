# 03 — Indexing pipeline, embeddings, and refresh

How 482 KB of generated OpenAPI JSON becomes 258 searchable vectors, what it costs, how staleness manifests, and what the automated version should look like.

Module names and endpoint paths below are invented. Counts, sizes and configuration values are exact, measured from the production pipeline run.

---

## The pipeline

```mermaid
flowchart TD
    A["Fetch: GET /module/v3/api-docs x7"]
    B["SwaggerDocumentSplitter<br/>comprehensive strategy"]
    C["LLM enrichment<br/>gpt-4o-mini per endpoint chunk"]
    D["Metadata stamping<br/>module, source_url, processed_at, api_version"]
    E["Embed + upsert<br/>batches of 50"]
    F[("Pinecone index<br/>258 vectors, 3072-d")]
    G["processing_stats.json"]

    A --> B --> C --> D --> E --> F
    E --> G
```

Five stages, run as a Jupyter notebook. That last fact is the pipeline's biggest weakness and I address it at the end.

## Stage 1 — Fetch

Seven HTTP GETs against the ERP gateway, one per module, each returning a `springdoc`-generated OpenAPI 3.0.3 document. Non-200 responses are logged and the module is skipped rather than aborting the run — with seven independent sources, one module being mid-deploy shouldn't cost you the other six.

Combined payload: **482 KB** of JSON.

| Module | Paths | Operations | Schemas | Tags |
|---|---|---|---|---|
| billing | 11 | 11 | 2 | 8 |
| hiring | 23 | 26 | 1 | 2 |
| accounts | 23 | 23 | 7 | 5 |
| payouts | 6 | 6 | 0 | 2 |
| workforce | 41 | 41 | 3 | 3 |
| compliance | 20 | 20 | 2 | 6 |
| commerce | 65 | 72 | 1 | 8 |
| **Total** | **189** | **199** | **16** | **34** |

Two things in that table are worth reading carefully. **Paths ≠ operations** — `hiring` has 23 paths but 26 operations, and `commerce` has 65 paths but 72, because some paths carry more than one HTTP method. The chunker splits on path × method, so operations is the number that matters. And **16 schemas across 199 operations is remarkably few**: these are `springdoc` specs from controllers that mostly take primitive query parameters and return untyped objects. Two of the sixteen are Jackson's `JsonNode` and `ObjectNode`, which carry no property information at all. The spec is thin, and that thinness is the reason the enrichment stage exists.

## Stage 2 — Split

`create_swagger_splitter(strategy="comprehensive", chunk_size=2000, chunk_overlap=200)`. Full treatment in [docs/01](./01-openapi-aware-semantic-chunking.md).

| Module | Overview | Tag groups | Endpoint chunks | Schema chunks | Total |
|---|---|---|---|---|---|
| billing | 1 | 8 | 11 | 2 | 22 |
| hiring | 1 | 2 | 26 | 1 | 30 |
| accounts | 1 | 5 | 23 | 7 | 36 |
| payouts | 1 | 2 | 6 | 0 | 9 |
| workforce | 1 | 3 | 41 | 3 | 48 |
| compliance | 1 | 6 | 20 | 2 | 29 |
| commerce | 1 | 8 | 74 | 1 | 84 |
| **Total** | **7** | **34** | **201** | **16** | **258** |

201 endpoint chunks from 199 operations: **two operations in `commerce` exceeded the 2,000-character ceiling** and were split into sub-chunks by the character-level fallback, each fragment inheriting the parent's metadata plus `chunk_index` and `total_chunks`. One percent of the corpus needed the fallback.

## Stage 3 — LLM enrichment

The highest-leverage stage, and the highest-risk one.

A generated spec gives you `summary: "getAdditionalCompensationInfoUsingGET"` and `tags: ["compensation-controller"]`. A user asks "how do I look up someone's allowances?" Those two strings do not embed near each other, because the spec contains no natural-language statement of purpose — only Java identifiers.

Every endpoint chunk goes through `gpt-4o-mini` (`temperature=0.3`, `max_tokens=200`) with a prompt that supplies method, path, summary, `operationId`, tags and the first five parameters, and asks for 1–2 sentences covering **what the endpoint does in business terms** and **when you would use it** — explicitly excluding technical detail, since the technical detail is already in the chunk beneath.

```python
desc = llm.invoke(ENRICH_PROMPT.format(
    method=method, path=path,
    summary=op.get("summary", ""),
    operation_id=op.get("operationId", ""),
    tags=", ".join(op.get("tags", [])),
    params=summarise(op.get("parameters", [])[:5]),
))
doc.page_content = f"**AI-Enhanced Description**: {desc.content}\n\n{doc.page_content}"
doc.metadata["synthetic_description"] = desc.content
doc.metadata["enhanced"] = True
```

*Illustrative — simplified from the production implementation.*

The `[:5]` parameter truncation bounds the prompt on wide endpoints. Failures fall back to a deterministic template (`"API endpoint in {module} module: {summary or operation_id}"`) so a transient API error degrades one chunk rather than aborting the module.

### The measured impact

| Metric | Value |
|---|---|
| Endpoint chunks enriched | **201** (all of them) |
| Enriched content | **219,938 characters** |
| Raw spec content | 65,616 characters |
| Total corpus | 285,554 characters |
| **Generated share of what gets embedded** | **77%** |

Three-quarters of the embedded corpus is text that did not exist in the source specification. That is a striking number and it cuts both ways.

**Why it works:** it is a one-time, offline cost that permanently closes the vocabulary gap between how engineers ask and how `springdoc` names. Doing the equivalent at query time (query expansion) pays the cost on every request and can't help the embedding itself.

**Why it's risky:** a wrong synthetic description makes an endpoint *findable under the wrong question*. Two mitigations are in place. First, the description is stored separately in `metadata["synthetic_description"]`, so it is auditable and can be regenerated or removed without re-deriving the chunk. Second — and this is the important one — **the raw spec facts remain verbatim beneath it**: path, method, parameter names, types, required flags, response codes. The generated prose improves *findability*; it is never the source of the answer's *details*.

There is a defect in the pipeline's own reporting worth flagging, since it's the kind of thing that quietly poisons a metrics dashboard: the notebook prints an "enhancement rate" of 106.3%, computed as `enhanced_chunks / total_paths` (201/189). It divides endpoint *chunks* by *paths*, two different denominators. The correct statement is that 201 of 201 endpoint chunks were enriched — 100% coverage of 199 operations across 189 paths. I mention it rather than quietly using the right number because a metric that can exceed 100% is a bug, and shipping it is a small lesson in checking your own instrumentation.

## Stage 4 — Metadata stamping

Every chunk gets `module`, `source_url`, `processed_at` (ISO timestamp) and `api_version`, on top of the type-specific metadata the splitter attached. Endpoint chunks additionally carry `synthetic_description` and `enhanced`.

Observed metadata key sets by chunk type:

| Chunk type | Keys |
|---|---|
| `api_overview` | `chunk_type`, `api_title`, `api_version`, `source_type`, `module`, `source_url`, `processed_at`, `text` |
| `tag_group` | + `tag_name`, `endpoint_count`, `endpoints[]` |
| `endpoint` | + `endpoint_path`, `http_method`, `operation_id`, `tags[]`, `synthetic_description`, `enhanced` |
| `schema` | + `schema_name`, `schema_type`, `properties[]`, `required_fields[]` |

`source_url` is the piece that makes provenance possible end-to-end: given any retrieved chunk you can name the exact document it came from. It is also the field that should have been surfaced as a citation and wasn't.

## Stage 5 — Embed and upsert

`text-embedding-3-large` at **3072 dimensions** (set explicitly, not defaulted), 5 retries, 90-second timeout. Upserted to the Pinecone index in **6 batches of 50** — a rate-limit accommodation, not a throughput optimisation. Each batch is independently error-handled so a failure costs 50 documents rather than the run. The observed run indexed **258 of 258 with zero failures**.

### Why `text-embedding-3-large`

| Model | Dims | Rel. cost | Verdict |
|---|---|---|---|
| `text-embedding-ada-002` | 1536 | 1.0× | Used in the earlier code-index spike. Superseded; weaker retrieval, no dimension control. |
| `text-embedding-3-small` | 1536 | 0.5× | Cheapest, and the obvious pick at scale. Not at this scale. |
| **`text-embedding-3-large`** | **3072** | **6.5×** | **Chosen.** Best retrieval quality available; `dimensions` parameter leaves a shrink path. |

The corpus is ~71,388 estimated tokens. A full re-index is a fraction of a cent of embedding spend — and it is **dwarfed by the 201 `gpt-4o-mini` enrichment calls in the same pipeline**, which are the actual cost driver. When the price gap between the best model and the cheapest is measured in cents per full rebuild, choosing the cheaper one trades recall for a rounding error. Storage of 258 × 3072 float32 vectors is negligible.

The reasoning inverts at a different scale. At a million chunks, 6.5× on embeddings plus double the index storage is a real budget line, and `3-small` — or `3-large` truncated to 1024 dimensions via the `dimensions` parameter — becomes the right answer. Setting `EMBEDDING_DIMENSIONS` explicitly in config rather than relying on the default is what keeps that door open.

## Refresh, and the staleness problem

**Refresh is manual.** Someone opens the notebook and runs it.

This is the pipeline's real weakness, and the source repository contains direct physical evidence of the drift it causes. The cached spec snapshot on disk (`data.json`, fetched one day before the indexing run) records 188 paths and 198 operations, with the `payouts` module showing 5 paths. The indexing run the next day recorded **189 paths, 199 operations, and 6 paths in `payouts`**. An endpoint was added to a live ERP module between a Thursday and a Friday, and the only reason I can tell you that is that two artefacts with different timestamps happened to survive in the working tree.

That is the failure mode in miniature: **the ERP ships continuously; the index does not.** Between refreshes the system will confidently describe an endpoint surface that no longer matches production. For a service whose entire value is being trustworthy about what exists, this is the most consequential unfixed issue in the project — more so than the session-store problem, because that one at least fails loudly.

Two secondary problems compound it:

**Upserts don't delete.** The pipeline adds documents; it never removes them. A deleted endpoint's chunk stays in the index indefinitely and remains retrievable. There is no reconciliation pass.

**The pipeline isn't in version control.** `.gitignore` excludes both `index/` and `*.ipynb`, so the splitter, the enrichment logic and the notebook live only in a working tree. The most valuable and least reproducible component of the system was never committed. That is the mistake I'd most want back.

## What the automated version looks like

```mermaid
flowchart TD
    T["Scheduled trigger<br/>nightly, or spec-change webhook"]
    F["Fetch 7 specs"]
    H["Hash each operation and schema"]
    D{"Changed vs<br/>manifest?"}
    S["Split changed units only"]
    E["Enrich changed endpoint chunks"]
    U["Upsert by deterministic ID"]
    X["Delete vectors absent from<br/>current spec (reconcile)"]
    V["Run golden-set eval<br/>fail on recall regression"]
    M["Write manifest + stats"]

    T --> F --> H --> D
    D -->|no| M
    D -->|yes| S --> E --> U --> X --> V --> M
```

The pieces, in the order I'd build them:

1. **Deterministic chunk IDs.** `sha1(module + path + method)` for endpoints, `sha1(module + schema_name)` for schemas. Turns blind adds into true upserts and makes the reconcile step possible.
2. **A manifest.** Persist a per-unit content hash from each run. Diff against it to compute added / changed / removed. On a typical day the diff is empty and the run costs seven HTTP GETs.
3. **Incremental enrichment.** Only re-generate the description for operations whose spec content actually changed. Today every run pays all 201 LLM calls; with a manifest, a typical run pays zero.
4. **Reconcile deletions.** Anything in the manifest but absent from the current spec gets deleted from the index. Without this, the index only ever grows and gets progressively less truthful.
5. **A golden set gating the run.** `query_helper.create_query_examples()` already contains seven representative queries labelled with their expected retrieval type. Expanded to 30–50 questions, each labelled with the endpoint path or schema name that **must** appear in the top-8, this becomes a recall check the refresh must pass before the new vectors are considered live. Given that 77% of the embedded corpus is LLM-generated, this is the measurement that tells you whether enrichment is helping — and its absence is the single largest gap in the project. I have no retrieval precision or recall number and will not invent one.
6. **Convert the notebook to a CLI module and commit it.** `python -m index.build --modules all --dry-run` with the splitter, fixtures and a real pytest suite alongside it.

Steps 1–4 are a day's work and remove the staleness class entirely. Step 5 is the one that would have told me whether the most expensive design decision in the system was correct.

---

← [Case study](../README.md) · [01 — OpenAPI-aware semantic chunking](./01-openapi-aware-semantic-chunking.md) · [02 — LangGraph ReAct retrieval agent](./02-langgraph-react-retrieval-agent.md)
