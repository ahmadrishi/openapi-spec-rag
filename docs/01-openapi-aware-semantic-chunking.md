# 01 — OpenAPI-aware semantic chunking

The centrepiece of this system. Everything else — the agent, the embeddings, the FastAPI wrapper — is assembly of well-known parts. This is the part I had to design.

Module names, endpoint paths and proprietary schema names below are invented. Counts, sizes and configuration values are exact, measured from the production pipeline run.

---

## Why generic chunking fails on an OpenAPI document

A prose document degrades gracefully under fixed-size chunking. Cut a paragraph in half and each half is still readable; retrieval finds one, the LLM copes.

An OpenAPI document does not degrade gracefully, because it is not prose — it is a tree where **meaning is positional**. Consider what an operation actually is in the source JSON:

```json
"/compliance/document/list-for-agreement": {
  "get": {
    "tags": ["document-controller"],
    "summary": "getDocuments",
    "operationId": "getDocumentsUsingGET",
    "parameters": [
      { "name": "agreementId", "in": "query", "required": true,
        "schema": { "type": "integer", "format": "int64" } }
    ],
    "responses": { "200": { "description": "OK", ... } },
    "security": [{ "Authorization": [] }]
  }
}
```

The string `"agreementId"` means "a required query parameter of `GET /compliance/document/list-for-agreement`" **only because of where it sits**. Nothing in that fragment says so. Move it 200 characters and it means nothing at all.

Now run `RecursiveCharacterTextSplitter(chunk_size=2000, separators=["\n\n", "\n", ". ", " ", ""])` over the serialised document. The separators are prose separators. Applied to JSON they find nothing meaningful, so the splitter falls back to `" "` and then to raw character position. You get chunks like this:

```text
"format": "int64"}}], "responses": {"200": {"description": "OK", "content":
{"*/*": {"schema": {"type": "object"}}}}}, "security": [{"Authorization":
[]}]}}, "/compliance/intake/attach-file/{workerId}": {"post": {"tags":
["intake-controller"], "summary": "attachFile", "operationId": "attachFileU
```

Three specific failures compound here:

1. **Orphaned parameters.** The chunk opens with the tail of a parameter whose owning operation was cut away. Embedded, it is noise.
2. **Split operations.** `POST /compliance/intake/attach-file/{workerId}` starts at the end of this chunk and continues in the next. Neither chunk can answer a question about it.
3. **Truncated paths.** `"operationId": "attachFileU` — the identifier is cut mid-token. An LLM handed this will complete it plausibly and wrongly, which is the single most dangerous failure mode for a system whose output is "call this endpoint".

There is no chunk size that fixes this. Smaller chunks fragment more operations; larger chunks bundle unrelated operations together and dilute the embedding. The problem isn't the size, it's that the splitter has no model of what the document *is*.

## The design: split on semantics, not characters

`SwaggerDocumentSplitter` (562 LOC) walks the OpenAPI object model and emits one chunk per **semantic unit**, rendering each as self-contained Markdown. Character-level splitting exists only as a last-resort fallback for pathologically large single operations.

```python
def split_document(self, spec: dict) -> list[Chunk]:
    ctx = self._global_context(spec)            # info, servers, securitySchemes
    chunks = [self._overview_chunk(spec, ctx)]  # 1 per module
    if self.preserve_relationships:
        chunks += self._tag_chunks(spec, ctx)   # 1 per tag that has operations
    chunks += self._endpoint_chunks(spec, ctx)  # 1 per path x method
    if self.extract_schemas:
        chunks += self._schema_chunks(spec, ctx)  # 1 per components.schemas entry
    return chunks
```

*Illustrative — simplified from the production implementation.*

Three flags (`include_global_context`, `preserve_endpoint_relationships`, `extract_schemas_separately`) are exposed through a factory offering three named strategies:

| Strategy | Global context | Tag chunks | Schema chunks | Intended use |
|---|---|---|---|---|
| `comprehensive` | ✓ | ✓ | ✓ | Production. What actually shipped. |
| `endpoint_focused` | ✓ | ✗ | ✗ | Endpoint lookup only; smaller index. |
| `lightweight` | ✗ | ✗ | ✗ | Minimal footprint / benchmarking baseline. |

## The four chunk types

### `api_overview` — 7 chunks, one per module

Title, description, version, contact, server URLs, the module's full tag list with descriptions, and computed statistics (total paths, total operations). This is the chunk that answers "what modules exist?" and "how do I authenticate?" — the questions that have no single endpoint.

**Metadata:** `chunk_type`, `api_title`, `api_version`, `source_type`.

### `tag_group` — 34 chunks, one per tag with operations

An index page for a controller. Tag name and description, then for every operation under that tag: method, path, summary, a compact parameter list (`name (type) required/optional: description`), and which 2xx status codes it returns.

This chunk type earns its place on breadth questions — "what can I do with documents?" — where the right answer is a list, not a single endpoint. Without it, a top-8 retrieval returns eight endpoint chunks that may or may not be the whole set, with no signal about completeness. The tag chunk states the count explicitly (`## Available Endpoints (11 total)`).

**Metadata:** `tag_name`, `endpoint_count`, and `endpoints[]` — an array of `"METHOD /path"` strings, which makes the relationship queryable rather than only readable.

### `endpoint` — 201 chunks, one per path × method

The workhorse. Rendered Markdown containing:

- `# {METHOD} {path}` header and the summary
- Owning controller (tags), `operationId`, description
- **Every parameter** with its own subsection: name, location (`query`/`path`/`header`), type, format, required flag, description
- **Request body**: content types, and either the schema name (if `$ref`) or the inlined literal schema JSON (if declared inline)
- **Every response**: status code, description, content type, schema name or type
- **Security**: scheme names and scopes

The design goal is that this chunk answers a question **standalone**, without needing sibling chunks. The parameter block is the reason — for the ~85% of operations that carry no `$ref`, everything a caller needs is in one chunk: the exact path, the method, every parameter with its type and required flag, and what comes back.

**Metadata:** `endpoint_path`, `http_method`, `operation_id`, `tags[]`, plus `synthetic_description`, `enhanced`, and `chunk_index`/`total_chunks` when sub-split.

### `schema` — 16 chunks, one per `components.schemas` entry

Name, title, type, description, then each property as a subsection with type, format, description and — importantly — enum values rendered as `**Possible Values**: PENDING, ACTIVE, CLOSED`. Then the required-field list.

**Metadata:** `schema_name`, `schema_type`, `properties[]`, `required_fields[]`. The `properties[]` array means a caller can filter for "schemas containing a field called `agreementId`" without a text search.

## The `$ref` decision

This is the design choice most worth defending, because I made the *opposite* call from the textbook one.

### What the textbook says

Dereference every `$ref` before chunking. Walk the operation, replace each `{"$ref": "#/components/schemas/X"}` with the body of `X`, recursively, maintaining a visited-set so a schema that references itself (`Node.children: array<Node>`) doesn't recurse forever. Then chunk the fully-inlined operation. Every endpoint chunk is then genuinely complete.

### What I measured first

Before writing that machinery, I measured the actual corpus:

| Question | Answer |
|---|---|
| Operations in the analysed spec snapshot | 198 |
| Operations containing any schema `$ref` | **30** (15%) |
| Distinct schemas referenced by operations | **16** |
| Referenced schemas missing from `components` | **0** |
| Schemas whose own definition contains a `$ref` | **0** |

That last row is the one that decided it. **There is not a single nested reference in this corpus, therefore there are no cycles to detect.** The specs are `springdoc`-generated from Spring controllers whose DTOs are flat — and two of the sixteen "schemas" are Jackson's untyped `JsonNode` and `ObjectNode`, which carry no property information at all.

Building recursive dereferencing with cycle detection would have been machinery for a problem that provably did not exist in this corpus, while inflating 30 chunks and leaving 168 untouched.

### What I did instead

The splitter emits the pointer **by name**:

```python
if "$ref" in schema:
    ref_name = schema["$ref"].rsplit("/", 1)[-1]
    parts.append(f"**Schema**: {ref_name}")
else:
    parts.append(f"**Schema**: {json.dumps(schema, indent=2)}")
```

*Illustrative — simplified from the production implementation.*

Inline (non-`$ref`) schemas are serialised in full — so the *only* thing deferred is the named-component case. The named component always exists as its own `schema` chunk, and the ReAct agent resolves the pointer at query time with a second retrieval. The soft link is deliberate:

```mermaid
flowchart LR
    Q["Q: what body does<br/>the file-attach endpoint take?"]
    E["endpoint chunk<br/>POST /compliance/intake/attach-file<br/>says: Schema: AttachFileDto"]
    S["schema chunk<br/>AttachFileDto<br/>fileId int64, fileTag string"]
    A["answer with path,<br/>method and body fields"]

    Q -->|"hop 1: retrieve"| E
    E -->|"agent reads a name it lacks"| S
    S -->|"hop 2: retrieve"| A
```

### The honest trade-off

**Cost:** an extra agent turn and an extra retrieval on body-shape questions against the 15% of operations that carry a `$ref`. If the second retrieval misses, the answer is incomplete. There is no guarantee the schema chunk ranks in the top-8 for a query derived from the schema name.

**Benefit:** chunks stay at ~1,100 characters average, and the endpoint chunk never carries a payload it may not need. The alternative — inlining a large DTO into every operation that touches it — duplicates the same text across many chunks and dilutes each one's embedding toward the DTO's vocabulary rather than the operation's purpose.

**What would change my mind:** a corpus with deep, mutually-recursive DTOs, or one where most operations carry bodies. Then the second hop stops being an occasional cost and becomes the common path, and inlining with a visited-set and a depth cap is clearly correct. The right lesson isn't "don't inline `$ref`s" — it's **measure the reference topology before you build the resolver**.

A hybrid I'd build today: inline schemas below a size threshold (say 400 characters, which covers most flat DTOs), reference larger ones by name, and always emit the standalone schema chunk regardless. That gets single-hop answers for the common case without unbounded chunk growth.

## Chunk sizing and the oversize fallback

`chunk_size=2000` characters, `chunk_overlap=200`. The ceiling applies **only to endpoint chunks**; an endpoint chunk over 2,000 characters is passed to `RecursiveCharacterTextSplitter` and each fragment inherits the parent's metadata plus `chunk_index` and `total_chunks`, so a retrieval hit on fragment 2 of 3 still knows exactly which operation it belongs to.

Measured on the real corpus:

| Metric | Value |
|---|---|
| Total chunks | 258 |
| Average chunk size | **1,107 characters** |
| Total corpus | 285,554 characters (~71,388 est. tokens) |
| Operations exceeding the 2,000-char ceiling | **2 of 199** (1%) |
| Sub-chunks produced by the fallback | 2 |

Both oversize operations were in the largest module. Everything else fit in one chunk. The 2,000-character ceiling was chosen as a comfortable embedding window that still leaves room for eight retrieved chunks plus conversation history in the model's context — and the measured average landing at 1,107 says the semantic boundaries, not the ceiling, are what actually determine chunk size. That is the design working as intended.

**The known gap:** tag-group and schema chunks are **not** size-capped. A tag with 74 operations, or a schema with 200 properties, is emitted at whatever length results. It did not bite on this corpus, but it is unguarded, and it is on the list in the [README's "What I'd Do Differently"](../README.md#what-id-do-differently).

## Before and after, concretely

**Question:** *"What do I need to send to attach a file during compliance intake?"*

### With `RecursiveCharacterTextSplitter` over the raw JSON

Top hits are character-window fragments. A representative one:

```text
]}, "/compliance/intake/attach-file/{workerId}": {"post": {"tags": ["intake-
controller"], "summary": "attachFile", "operationId": "attachFileUsingPOST",
"parameters": [{"name": "workerId", "in": "path", "description": "workerId",
"required": true, "style": "simple", "schema": {"type": "string"}}], "requ
```

The request body is cut off at `"requ`. The model has the path and one path-parameter, and no body information. It will either omit the body or invent one. Neither is acceptable.

### With `SwaggerDocumentSplitter`

Hop 1 retrieves one atomic chunk:

```markdown
**AI-Enhanced Description**: Attaches a supporting document to a worker's
compliance intake record. Use this when uploading identity or clearance
paperwork during onboarding.

# POST /compliance/intake/attach-file/{workerId}

**Summary**: attachFile
**Controller**: intake-controller
**Operation ID**: attachFileUsingPOST

## Parameters

### workerId
- **Location**: path
- **Type**: string
- **Required**: **Required**

## Request Body
**Content-Type**: application/json
**Schema**: AttachFileDto

## Responses
### 200
**Description**: OK

## Security
- **Authorization**: No specific scopes
```

The agent has the exact path, the method, the path parameter and its type, the content type — and a named pointer it knows it hasn't resolved. Hop 2 retrieves:

```markdown
# Schema: AttachFileDto

**Title**: AttachFileDto
**Type**: object

## Properties

### fileId
- **Type**: integer
- **Format**: int64

### fileTag
- **Type**: string
```

Two retrievals, a complete and verifiable answer, and every factual detail traceable to a chunk rather than to the model's priors.

## What I'd change

1. **Hybrid `$ref` handling** — inline small schemas, reference large ones, always emit the standalone schema chunk. Best of both without unbounded growth.
2. **Cap every chunk type**, not just endpoints.
3. **Real tests.** `index/test_swagger_splitter.py` is named like a test suite and contains none — it is a demonstration script that prints statistics with zero assertions, and `pytest.ini` scopes `testpaths` to `tests/` so it never runs anyway. The invariants worth asserting are obvious and cheap: chunk count equals `1 + tags_with_ops + operations + schemas` (before sub-splitting), every endpoint chunk carries a non-empty `endpoint_path` and `http_method`, no chunk exceeds the ceiling, every `$ref` name emitted has a corresponding schema chunk.
4. **Emit the `$ref` graph as metadata.** Every endpoint chunk already knows which schema names it points at; writing them into a `referenced_schemas[]` metadata array would let the retriever fetch both hops in one round-trip via a metadata filter, collapsing the multi-hop cost to zero for the common case. This is the single cheapest improvement available and I did not do it.

---

← [Case study](../README.md) · [02 — LangGraph ReAct retrieval agent](./02-langgraph-react-retrieval-agent.md) · [03 — Indexing pipeline and refresh](./03-indexing-pipeline-and-refresh.md)
