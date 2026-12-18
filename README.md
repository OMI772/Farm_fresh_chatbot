# 🌱 FarmFresh AI

A production-ready, multi-tool RAG assistant for a farm-produce and gardening-supplies company.
Built with **LangGraph**, **Streamlit**, **PostgreSQL + pgvector** and the **Model Context Protocol (MCP)**.

FarmFresh AI answers farming questions from a curated knowledge base (with citations), tracks
orders, searches the web for current information, and can do several of these **in parallel for
one message**. Every chat is saved and automatically named from its content, like Claude.

## Features

| Area | What it does |
|---|---|
| **Orchestrator** | LangGraph router classifies each message and fans out to one or more specialist agents in parallel, then a single node writes one grounded answer. |
| **RAG** | 15 knowledge-base documents chunked, embedded (MiniLM) and stored in pgvector; answers cite document IDs like `[FF-004]`. |
| **Tools** | Knowledge base, order tracking, DuckDuckGo web search. |
| **MCP** | FarmFresh tools exposed as an MCP server (stdio or HTTP); the app can call its order tool *through* MCP. |
| **Named sessions** | After the first answer, an LLM writes a 2–6 word title; sidebar groups chats by Today / Yesterday / Previous 7 days / Older, with search, rename and delete. |
| **UI** | Custom-themed Streamlit: hero welcome screen, suggestion cards, live routing status, route chips, sources panel, thumbs feedback. |
| **Production** | Typed settings, structured JSON logs, guardrails, rate limiting, graceful fallbacks, Docker + Compose, health check, CI, offline unit tests. |

## Architecture

```mermaid
flowchart LR
    user([User]) --> ui["Streamlit UI<br/>app.py · ui/"]
    ui --> svc["ChatService<br/>services/chat_service.py"]
    svc --> graph

    subgraph graph["LangGraph orchestrator · graph/"]
        direction LR
        router{{"router<br/>guardrails + intent"}}
        kb["knowledge_base<br/>agent"]
        ord["order_tracking<br/>agent"]
        web["web_search<br/>agent"]
        synth["synthesize<br/>grounded answer"]
        router -- Send --> kb & ord & web
        router -- "general / blocked" --> synth
        kb & ord & web --> synth
    end

    kb --> pgv[("pgvector<br/>embeddings")]
    ord -- "local" --> orders["Order service"]
    ord -- "ORDER_TOOL_TRANSPORT=mcp" --> mcp["FarmFresh MCP server<br/>mcp_server/"]
    mcp --> orders
    web --> ddg["DuckDuckGo"]
    router & synth & titles --> llm["LLM<br/>Groq / OpenAI-compatible / Ollama"]
    svc --> titles["TitleService"]
    svc --> threads[("chat_threads<br/>titles")]
    graph --> ckpt[("Postgres checkpointer<br/>messages")]

    ext([Claude Desktop / IDE agents]) -. MCP .-> mcp
```

### One turn, step by step

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant UI as Streamlit
    participant CS as ChatService
    participant R as router
    participant A as agents (parallel)
    participant S as synthesize
    participant DB as Postgres

    U->>UI: "Track FF1001 and what if an item arrives damaged?"
    UI->>CS: stream_reply(thread_id, prompt)
    CS->>R: guardrails, then LLM route decision
    R-->>UI: plan: [order_tracking, knowledge_base]
    par fan-out with Send
        R->>A: order_tracking(order_id=FF1001)
    and
        R->>A: knowledge_base(query)
    end
    A-->>UI: tool results (status lines)
    A->>S: results merged into state
    S-->>UI: answer tokens (streamed)
    S->>DB: checkpoint saved
    CS->>DB: first turn only: LLM title saved to chat_threads
    UI-->>U: answer, route chips, sources
```

### How the orchestrator works

1. **router** (`graph/router.py`): input guardrails run first (length, prompt-injection
   patterns). An LLM with structured output (`RouteDecision`) then picks routes and rewrites
   the message as a standalone query, so follow-ups like "how often should I water it?" become
   searchable. If the LLM call fails, a keyword heuristic takes over and routing never blocks.
2. **dispatch** (`graph/workflow.py`) turns each route into a LangGraph `Send`. Several routes
   run **in parallel** in one superstep.
3. **agents** (`graph/nodes.py`) wrap the tools in `tools/`. Each returns a `ToolResult`
   (`ok`, `content`, `sources`) and never raises.
4. **synthesize** writes one answer from the system policy, the conversation, and all tool
   results, citing sources. A custom reducer resets `tool_results` at the start of every turn.

| Route | Agent / tool | Backed by |
|---|---|---|
| `knowledge_base` | `tools/knowledge_base.py` | pgvector similarity search (`rag/retriever.py`) |
| `order_tracking` | `tools/orders.py` | order service, in-process or **via MCP** |
| `web_search` | `tools/web_search.py` | DuckDuckGo (`ddgs`) |
| `general` | none | answered directly |

### MCP use case

`mcp_server/server.py` is a FastMCP server that exposes FarmFresh to any MCP client:

| Kind | Name | Purpose |
|---|---|---|
| Tool | `track_order(order_id)` | Order status and ETA |
| Tool | `search_knowledge_base(query, k)` | RAG passages with document IDs |
| Tool | `list_documents()` | Catalogue of KB documents |
| Resource | `farmfresh://policy` | The answering and safety policy |
| Resource | `farmfresh://documents/{id}` | Full text of one document |
| Prompt | `grounded_answer(question)` | Template for cited answers |

There are two ways to use it:

- **Inside the app.** Set `ORDER_TOOL_TRANSPORT=mcp` and the order agent calls `track_order` over MCP.
  It uses stdio by default, or `MCP_SERVER_URL` for the HTTP container. This is how a team would consume tools owned by
  another team (e.g. Orders) without importing their code.
- **From Claude Desktop / Claude Code / IDE agents.** Add this to the client's MCP config:

  ```json
  {
    "mcpServers": {
      "farmfresh": {
        "command": "python",
        "args": ["-m", "mcp_server.server"],
        "cwd": "/path/to/Farm_fresh_chatbot"
      }
    }
  }
  ```

## Project structure

```
Farm_fresh_chatbot/
├── app.py                      # Streamlit entry point
├── ui/                         # view components + styles.css
├── services/
│   ├── container.py            # composition root (builds everything once)
│   ├── chat_service.py         # UI-facing service: stream_reply, threads
│   ├── title_service.py        # LLM chat titles with keyword fallback
│   ├── order_service.py        # order backend (mock)
│   └── mcp_client.py           # sync MCP client (stdio / HTTP)
├── graph/                      # LangGraph orchestrator
│   ├── state.py  router.py  nodes.py  workflow.py  prompts.py  guardrails.py
├── tools/                      # knowledge_base, orders, web_search, registry
├── rag/                        # vectorstore, ingestion CLI, retriever
├── mcp_server/server.py        # FarmFresh MCP server
├── dao/                        # Postgres pool + chat_threads repository
├── config/settings.py          # typed settings (pydantic-settings)
├── core/                       # logging, LLM factory
├── data/knowledge_base/        # FF-001 … FF-015 Markdown documents
├── evals/                      # retrieval + generation evaluation harnesses
├── tests/                      # offline unit tests (no DB / LLM / network)
├── Dockerfile  docker-compose.yml  .github/workflows/ci.yml
└── .streamlit/config.toml      # theme + production server flags
```

## Quick start

### Option A: Docker (recommended)

```bash
cp .env.example .env          # set LLM_API_KEY (Groq) or LLM_PROVIDER=ollama
docker compose up -d --build  # Postgres+pgvector and the app
docker compose run --rm ingest  # load the knowledge base (first run)
```

Open http://localhost:8501. Optional MCP over HTTP: `docker compose --profile mcp up -d mcp`.

### Option B: local Python

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.10+   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
docker compose up -d db        # or any Postgres 14+ with the pgvector extension
python -m rag.ingestion        # idempotent; --reset to rebuild
streamlit run app.py
```

## Configuration

All settings live in `config/settings.py` and are read from `.env`. The main ones:

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | none (required) | Postgres with pgvector |
| `LLM_PROVIDER` | `openai_compatible` | or `ollama` |
| `LLM_MODEL` / `ROUTER_MODEL` | `openai/gpt-oss-120b` / same | answer model / cheaper routing + titles model |
| `LLM_BASE_URL`, `LLM_API_KEY` | none | `GROQ_*` names also work |
| `RETRIEVAL_K`, `RETRIEVAL_MAX_DISTANCE` | `4`, `0.8` | chunks retrieved, weak-match cut-off |
| `ENABLE_WEB_SEARCH` | `true` | turn the web agent off |
| `ORDER_TOOL_TRANSPORT` | `local` | `mcp` routes order lookups through MCP |
| `MAX_INPUT_CHARS`, `RATE_LIMIT_PER_MINUTE` | `2000`, `20` | guardrails |
| `LOG_JSON` | `false` | JSON logs for production |

## Production readiness checklist

- **No import-time side effects.** DB, models and LLM clients are built lazily in `services/container.py` and cached once per process.
- **Graceful degradation.** Router falls back to heuristics, tools return `ok=False` instead of raising, LLM errors become a friendly message, and a startup failure shows a setup page.
- **Idempotent ingestion.** Deterministic chunk IDs (`FF-004_0`) mean re-runs update instead of duplicating.
- **Guardrails.** Input length, prompt-injection patterns, per-session rate limit, grounded system policy, and tool output treated as data.
- **Observability.** Structured logs with route, agent timings and turn latency; optional LangSmith tracing; feedback events logged.
- **Deployment.** Non-root Docker image with CPU-only torch and a baked embedding model, `/_stcore/health` health check, Compose for db/app/ingest/MCP.
- **Quality gates.** `ruff` + `pytest` in CI. Unit tests cover routing, parallel fan-out, state reset, guardrails, titles, ingestion IDs, and a real MCP stdio round trip.
- **Evaluation.** `evals/` measures retrieval (precision/recall@k, MRR) and generation (faithfulness, relevance, abstention).
  On the 30-question set at k=4, recall is 0.889, hit rate 1.000 and MRR 0.978.

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
python -m evals.farmfresh_rag_retrieval_eval.evaluate_retrieval     # needs ingested DB
```

## Tech stack

| Layer | Technology |
|---|---|
| UI | Streamlit 1.47+ (custom theme, `st.status`, `st.feedback`, popovers) |
| Orchestration | LangGraph `StateGraph`, `Send` fan-out, custom reducers |
| LLM | Groq / any OpenAI-compatible API, or Ollama |
| RAG | sentence-transformers MiniLM, `langchain-postgres` PGVector |
| Persistence | PostgreSQL: `PostgresSaver` checkpoints + `chat_threads` table |
| Tools | DuckDuckGo, order service, MCP (`mcp` Python SDK / FastMCP) |
| Ops | Docker, Compose, GitHub Actions, pydantic-settings, JSON logging |

## License

MIT
