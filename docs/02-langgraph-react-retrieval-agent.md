# 02 — The LangGraph ReAct retrieval agent

How query time works: the state, the single tool, the loop, the stopping condition, and how multi-hop questions get served.

Endpoint paths and schema names below are invented. Configuration values are exact.

---

## Why an agent and not a chain

The earlier prototype in this codebase used `RetrievalQA.from_chain_type(chain_type="stuff")` with `k=6`. It works like this: embed the question, retrieve six chunks, stuff them into a prompt, generate. One retrieval, always, then answer from whatever came back.

That is fine when the answer lives in one chunk. It fails in a specific and dangerous way when it doesn't. Ask *"what fields does the intake attach-file endpoint accept in its body?"* and the retrieval returns the endpoint chunk — which, by the design in [docs/01](./01-openapi-aware-semantic-chunking.md), names the schema (`**Schema**: AttachFileDto`) without carrying its body. The chain has no mechanism to go get it. The model, prompted to answer, will produce a body shape. It will look reasonable. It will be invented.

The whole point of switching to an agent is that **the model gets to decide it needs more information**, and act on that decision. The loop is what turns a soft reference into a resolvable one.

## Construction

```python
retriever_tool = create_retriever_tool(
    vector_store.as_retriever(search_kwargs={"k": 8}),
    name="swagger_api_retriever",
    description="Retrieve relevant Swagger API documentation chunks "
                "to answer user questions about the API",
)

agent = create_react_agent(
    llm,                        # temperature=0, 5 retries, 90s timeout
    [retriever_tool],
    checkpointer=MemorySaver(),
)
```

*Illustrative — simplified from the production implementation.*

Three deliberate choices in eight lines.

**One tool, not several.** The `query_helper` module contains seven specialised search functions — filter by chunk type, by module, by HTTP method, by exact path, find-similar, get-overview. None of them are exposed to the agent. They exist for index validation and for programmatic callers. Giving the agent seven tools would have meant seven tool descriptions competing for the model's attention on every turn, and a much larger space of wrong tool choices, in exchange for filtering that the semantic search already handles adequately at `k=8`. A single well-described tool is a smaller failure surface. This is a defensible call but not an obvious one — see [What I'd change](#what-id-change).

**`k=8`, from `RETRIEVER_K`.** Eight chunks at ~1,107 characters average is roughly 9K characters of context per retrieval — comfortable for two or three hops without crowding out conversation history. It is set high enough that a multi-type answer (an endpoint chunk *and* its schema chunk *and* the relevant tag chunk) can arrive in a single hop when the embeddings cooperate, which is the common case.

**`temperature=0`.** For a system whose failure mode is a plausible invented endpoint path, sampling diversity is pure downside.

## State

`create_react_agent` uses LangGraph's prebuilt `AgentState`: a single `messages` key holding an append-only list of LangChain messages, reduced with `add_messages`.

| Message type | Written by | Carries |
|---|---|---|
| `HumanMessage` | the caller | the question |
| `AIMessage` (with `tool_calls`) | the model | a decision to retrieve, plus the query string it chose |
| `ToolMessage` | the retriever tool | the concatenated text of the 8 retrieved chunks |
| `AIMessage` (with `content`) | the model | the final answer — terminal |

State is persisted by `MemorySaver` keyed on `thread_id`, which the service sets to the session ID:

```python
response = self.agent.invoke(
    {"messages": [{"role": "user", "content": question}]},
    config={"configurable": {"thread_id": session_id}},
)
```

*Illustrative — simplified from the production implementation.*

Because the checkpointer restores the full prior message list, a follow-up question re-enters the graph with the previous turn's `ToolMessage` observations already in state. "And what does it return?" does not re-retrieve — the endpoint chunk is already in the conversation. That is a real latency and cost saving on the second and subsequent turns of a session, and it is the reason the checkpointer is worth the state-management burden.

## The loop

```mermaid
stateDiagram-v2
    [*] --> Reason: "HumanMessage appended to state"
    Reason --> Retrieve: "AIMessage carries tool_calls"
    Retrieve --> Reason: "ToolMessage with 8 chunks appended"
    Reason --> Answer: "AIMessage carries content, no tool_calls"
    Answer --> Persist: "MemorySaver writes thread state"
    Persist --> [*]
    Reason --> Error: "OpenAI or Pinecone fails after 5 retries"
    Retrieve --> Error: "retriever raises"
    Error --> [*]: "RAGServiceError to HTTP 500"
```

**Reason.** The model sees the full message history and decides: do I have enough to answer, or do I need to retrieve? If retrieving, it also *writes the query* — which is where a lot of the value sits. The user's question is rarely the best retrieval query. "How do I look up someone's allowances?" may be reformulated by the model into something closer to the enriched chunk vocabulary, and on the second hop the query is typically just a bare schema name.

**Retrieve.** The tool runs a similarity search at `k=8` and returns the concatenated chunk text as a `ToolMessage`.

**Answer.** The model emits content with no tool calls. The graph terminates.

## Stopping conditions

There are three, and only one of them is configured by me:

| Condition | Mechanism | Configured? |
|---|---|---|
| Model emits content without a tool call | ReAct terminal state | Standard |
| LangGraph recursion limit reached | LangGraph default | **Not overridden** |
| Upstream error after 5 client retries | Exception propagates | Client-level |

**No explicit hop cap is set**, and I should have set one. The loop is bounded only by the model's judgement plus LangGraph's default recursion limit. On the observed workload this was never a problem — questions resolve in one or two hops — but a pathological or adversarial question could burn several turns before hitting the framework default, and the caller has no timeout budget expressed anywhere in the request path. An explicit `recursion_limit` of 6 or so would bound worst-case latency and cost at negligible risk, since nothing legitimate needs more than three hops.

The upside of *not* forcing an answer deserves stating, because it is the reason the design is safer than the chain it replaced: **"I could not find an endpoint for that" is a reachable terminal state.** A `RetrievalQA` chain is structurally obliged to answer from whatever it retrieved. The agent can retrieve, look at eight irrelevant chunks, and say so. For a corpus of 189 paths where a user may well ask about something that genuinely does not exist, that is the correct behaviour far more often than a confident fabrication.

## Multi-hop: "which endpoint returns the object that X accepts?"

This class of question is exactly what the soft `$ref` link and the agent loop were designed for together.

```mermaid
sequenceDiagram
    participant U as User
    participant G as ReAct agent
    participant T as "swagger_api_retriever (k=8)"

    U->>G: "which endpoint returns the object the intake attach-file endpoint accepts?"
    G->>T: "retrieve: intake attach file endpoint request body"
    T-->>G: "endpoint chunk: Schema: AttachFileDto"
    Note over G: "identified the DTO — now find producers of it"
    G->>T: "retrieve: AttachFileDto response schema"
    T-->>G: "schema chunk + endpoint chunks whose 200 response names AttachFileDto"
    Note over G: "sufficient — no further tool call"
    G-->>U: "GET /compliance/intake/attachment/{id} returns it — fields are fileId, fileTag"
```

Two structural properties make this work:

1. **Schema names appear as literal text in both directions.** An endpoint chunk that consumes `AttachFileDto` contains the string; an endpoint chunk that returns it contains the same string in its `## Responses` section. A retrieval on the schema name surfaces both producers and consumers, plus the schema chunk itself.
2. **Metadata is symmetric.** The schema chunk carries `properties[]` and `required_fields[]`; endpoint chunks carry `endpoint_path`, `http_method` and `operation_id`. An answer can cite concrete identifiers from both hops.

The failure mode is honest and worth naming: this depends on the schema name being distinctive enough to retrieve on. A DTO named `Request` or `ObjectNode` — and two of the sixteen schemas in this corpus *are* Jackson's untyped `JsonNode`/`ObjectNode` — retrieves poorly, because the name carries no semantic signal. Those cases degrade to "the body is an untyped JSON object," which is unhelpfully accurate: it's what the spec actually says.

## Extracting the answer

`create_react_agent` returns the full state dict. Getting the answer out of it is more defensive than it looks like it should be:

```python
def extract_answer(response) -> str:
    if isinstance(response, dict) and isinstance(response.get("messages"), list):
        for msg in reversed(response["messages"]):
            if getattr(msg, "type", None) == "ai" and (msg.content or "").strip():
                return str(msg.content)
            if isinstance(msg, dict) and (msg.get("content") or "").strip():
                return str(msg["content"])
        content = response.get("content") or response.get("text")
        if content:
            return str(content)
    if hasattr(response, "content"):
        return str(response.content)
    return str(response)
```

*Illustrative — simplified from the production implementation.*

The reason it walks the list **in reverse looking for non-empty AI content** rather than just taking `messages[-1].content`: an `AIMessage` that carries `tool_calls` has empty `content`. If the graph terminates in an unexpected state, or if a version change alters when the tool-call message is appended, the naive access returns `""` — an empty answer with a 200 status, which is worse than an error because nothing alerts. Across LangChain and LangGraph versions this same call site has returned message objects, plain dicts, and bare strings, so the fallback chain (dict access → attribute access → stringification → generic apology) is dependency-drift insurance, not paranoia.

## Concurrency

`agent.invoke()` is synchronous and takes seconds across multiple LLM round-trips. Called directly from an async FastAPI handler it would block the event loop for every concurrent request in that worker.

```python
response = await asyncio.get_event_loop().run_in_executor(
    None, self._invoke_agent, input_message, session_id
)
```

*Illustrative — simplified from the production implementation.*

This is the default thread pool, so parallelism is bounded by its size rather than by anything I chose. A dedicated, explicitly-sized executor would make the concurrency limit visible and tunable instead of implicit.

## Two session stores, and why

The agent's `MemorySaver` and the application's `SessionManager` both track conversation, and they are not redundant:

| | `MemorySaver` | `SessionManager` |
|---|---|---|
| Keyed by | `thread_id` (= session ID) | session ID |
| Contains | full agent state: tool calls, observations, intermediate reasoning | clean `role`/`content`/`timestamp` transcript |
| Consumer | the agent, on the next turn | `GET /sessions/{id}/history` |
| Bounds | LangGraph internal | 1,000 sessions, 3,600 s TTL, 50-message cap |

The alternative — deriving the API transcript from checkpointer state — means filtering tool-call noise on every read and coupling a public API response shape to a framework's internal state format. The duplication is the cheaper of the two.

Both are **in-process**, which is the architecture's main flaw at `--workers 4`. See [ARCHITECTURE §2](../ARCHITECTURE.md#2-container--service-view).

## What I'd change

1. **Set an explicit `recursion_limit`.** Six hops is generous; unbounded is not a decision, it's a default I inherited.
2. **Return the sources.** The `AnswerResponse` model has a `sources` field; `_extract_sources()` returns `None`. Every retrieved chunk carries `endpoint_path`, `http_method`, `module` and `source_url` in metadata — walking the `ToolMessage`s and surfacing that would let a caller verify a path exists before trusting the prose. For a system whose worst failure is an invented endpoint, this is arguably more valuable than the answer text.
3. **Give the agent a second, filtered tool.** A `lookup_schema_by_name(name)` tool doing an exact metadata filter on `schema_name` would make hop 2 deterministic instead of a similarity search that might miss. This directly addresses the multi-hop failure mode above, and the filtering code already exists in `query_helper`.
4. **Constrain the system prompt.** The agent runs on `create_react_agent`'s default prompt with no domain instruction. An explicit "only cite endpoint paths that appear verbatim in retrieved chunks; if none match, say so" would harden the exact behaviour the whole system exists to guarantee. This is the cheapest available improvement and I did not make it.
5. **Finish or delete the streaming endpoint.** `/chat/ask/stream` awaits the complete answer, then re-emits it in 50-character slices with a 100 ms sleep between them. LangGraph exposes an event stream; wiring the SSE endpoint to it would make streaming real. As shipped, it is strictly worse than the non-streaming endpoint.

---

← [Case study](../README.md) · [01 — OpenAPI-aware semantic chunking](./01-openapi-aware-semantic-chunking.md) · [03 — Indexing pipeline and refresh](./03-indexing-pipeline-and-refresh.md)
