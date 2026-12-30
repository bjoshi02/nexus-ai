# NexusAI

**Agentic RAG and AI Automation Platform**

NexusAI is a full-stack AI application combining retrieval-augmented generation (RAG), hybrid information retrieval, context optimization, and tool-using AI agents.

It provides a web interface for conversational AI, document-grounded question answering, and agent workflows with execution controls and human-in-the-loop approval.

**Live application:** https://nexusai-frontend-zeta.vercel.app/

**Backend:** https://nexusai-backend-wd2b.onrender.com

---

## Overview

NexusAI explores how to build a production-oriented AI application beyond a basic LLM chat interface.

Key capabilities:

- Conversational AI with configurable LLM providers.
- Advanced RAG with document processing and vector retrieval.
- Hybrid retrieval using dense search, PostgreSQL full-text search, BM25, and reciprocal rank fusion.
- Optional cross-encoder reranking.
- Query rewriting, decomposition, and retrieval routing.
- Context optimization through token budgeting, deduplication, and compression.
- Citation validation and evidence-aware answer generation.
- Agentic workflows with tool calling, execution guards, and validation.
- LangGraph orchestration and PostgreSQL checkpointing.
- Human-in-the-loop approval workflows.
- API rate limiting, health checks, and production configuration controls.

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | Next.js 16, React 19, TypeScript |
| UI | Tailwind CSS, shadcn/ui, Radix UI |
| Backend | Python 3.13, FastAPI, Pydantic |
| Database | PostgreSQL 17, pgvector |
| Retrieval | Dense search, PostgreSQL FTS, BM25, RRF |
| Agent orchestration | LangGraph, custom agent implementation |
| Persistence | PostgreSQL checkpointing |
| LLM providers | Ollama, OpenAI, Gemini |
| Embedding providers | Ollama, OpenAI, Gemini |
| Deployment | Vercel, Render, Neon |

## Architecture

```mermaid
flowchart TB
    U[User] --> FE[Next.js Frontend]
    FE --> API[FastAPI Backend]
    API --> CHAT[Chat API]
    API --> RAG[RAG API]
    API --> AGENT[Agent API]
    CHAT --> LLM[LLM Service]
    RAG --> PIPE[RAG Pipeline]
    AGENT --> GRAPH[LangGraph Agent]
    PIPE --> RET[Hybrid Retrieval]
    RET --> PG[(PostgreSQL + pgvector)]
    PIPE --> EMB[Embedding Service]
    GRAPH --> TOOLS[Tool Execution]
    GRAPH --> APPROVAL[Approval Workflow]
    GRAPH --> CHECKPOINT[Checkpointing]
    CHECKPOINT --> PG
    LLM --> PROVIDER[Ollama / OpenAI / Gemini]
    EMB --> PROVIDER
```

---

## Core Features

### 1. Conversational AI
- LLM-powered conversational interface.
- Configurable inference providers: Ollama, OpenAI, and Gemini.
- Independent model configuration for chat and agent workloads.

### 2. Advanced Retrieval-Augmented Generation
- PDF, TXT, and DOCX document ingestion.
- Recursive and token-aware text chunking.
- Document hashing and duplicate detection.
- Dense vector retrieval using PostgreSQL and pgvector.
- Sparse retrieval using PostgreSQL full-text search and BM25.
- Hybrid retrieval with Reciprocal Rank Fusion (RRF).
- Optional cross-encoder reranking.
- Query rewriting, decomposition, and retrieval routing.
- Metadata filtering and temporal document retrieval.
- Token-budgeted context optimization, deduplication, and compression.
- Citation validation and evidence-aware answer generation.

### 3. Agentic AI
- Custom agent implementation and LangGraph orchestration.
- Tool registration, execution, and validation.
- Calculator and RAG tools.
- Tool execution guards and iteration limits.
- Response validation and recovery.
- PostgreSQL-backed conversation checkpointing.
- Human-in-the-loop approval and rejection workflows.

### 4. Production Engineering
- Centralized environment configuration and validation.
- Provider-specific LLM and embedding configuration.
- API rate limiting.
- Production restrictions on ingestion and destructive operations.
- Health, liveness, and readiness endpoints.
- Structured application observability.
- Docker-based backend deployment.

## Repository Structure

```text
nexus-ai/
├── backend/
│   └── app/
│       ├── agents/          # Agent execution, tools, LangGraph, approvals
│       ├── api/             # Chat, RAG, and agent API routes
│       ├── core/            # Configuration, health, observability, rate limits
│       ├── database/        # Database connection and migrations
│       ├── models/          # Application data models
│       ├── rag/             # Retrieval, reranking, evaluation, context optimization
│       ├── repositories/    # Persistence and data access
│       └── services/        # LLM, embedding, and conversation services
├── frontend/
│   └── src/
│       ├── app/             # Next.js application routes
│       ├── components/      # Chat, documents, evaluation, and layout UI
│       ├── hooks/           # Frontend state and API hooks
│       ├── lib/             # API client and utilities
│       └── types/           # TypeScript types
├── infrastructure/
│   └── postgres/
│       ├── migrations/      # Versioned database migrations
│       └── init.sql
├── data/
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

## Local Development

### Prerequisites

- Python 3.13+
- Node.js and npm
- PostgreSQL 17 with pgvector
- Ollama
- Git

### 1. Clone the repository

```bash
git clone https://github.com/bjoshi02/nexus-ai.git
cd nexus-ai
```

### 2. Start PostgreSQL

```bash
docker compose up -d
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Update the local database credentials and provider configuration in `.env`. Never commit `.env` or expose API keys.

### 4. Prepare local models

```bash
ollama pull llama3.1:8b
ollama pull qwen3:8b
ollama pull nomic-embed-text
```

Ensure Ollama is running.

### 5. Start the backend

From the repository root, activate the project's virtual environment and install backend dependencies:

```bash
source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --reload --port 8000
```

Backend: http://localhost:8000

API documentation: http://localhost:8000/docs

### 6. Start the frontend

In a separate terminal:

```bash
cd frontend
npm install
```

Create or update `frontend/.env.local`:

```dotenv
NEXT_PUBLIC_API_URL=http://localhost:8000
```

Start the frontend:

```bash
npm run dev
```

Frontend: http://localhost:3000

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Overall health |
| GET | `/health/live` | Liveness probe |
| GET | `/health/ready` | Dependency readiness |
| POST | `/api/v1/chat` | Conversational AI |
| POST | `/api/v1/rag/ingest` | Ingest documents |
| POST | `/api/v1/rag/query` | Query the RAG pipeline |
| GET | `/api/v1/rag/stats` | Knowledge base statistics |
| GET | `/api/v1/rag/documents` | List indexed documents |
| DELETE | `/api/v1/rag/documents/{file_id}` | Delete a document |
| DELETE | `/api/v1/rag/index` | Clear the RAG index |
| POST | `/api/v1/agent/query` | Execute an agent request |
| POST | `/api/v1/agent/approval` | Submit an approval decision |

Document ingestion supports PDF, TXT, and DOCX files, subject to configured upload limits.

**Production restriction:** Document ingestion and destructive RAG operations are disabled in the deployed production environment.

## Evaluation and Benchmarks

NexusAI includes retrieval evaluation, answer evaluation, citation validation, and orchestration benchmarks.

### Retrieval evaluation

A 45-query evaluation dataset was used to compare retrieval strategies.

| Retrieval strategy | Precision@K | Recall@K | MRR |
|---|---:|---:|---:|
| Dense retrieval | 0.5467 | 0.8378 | 0.8722 |
| Sparse retrieval | 0.5133 | 0.7989 | — |
| Hybrid retrieval | 0.5200 | 0.8044 | 0.9111 |
| Reranked retrieval | 0.5600 | 0.8544 | — |
| Early query rewriting | 0.5933 | 0.9222 | — |

These are recorded development benchmark results, not production traffic measurements.

### Context optimization

Recorded evaluation using Top-K 10 and a 2,048-token context budget:

| Configuration | Average tokens | Budget violations |
|---|---:|---:|
| Baseline | 3,359.78 | 45 |
| Token-budgeted | 1,877.93 | 0 |
| Compressed | 1,276.60 | 0 |

The compressed configuration recorded:
- 96.67% evidence retention.
- 100% evidence preservation.
- 93.33% coverage.

### Agent orchestration

A local benchmark compared custom and LangGraph orchestration over 20 runs after 3 warm-up runs.

| Implementation | Recorded mean orchestration time |
|---|---:|
| Custom agent | 0.203 ms |
| LangGraph | 3.717 ms |

This measures the tested orchestration path, not end-to-end LLM response latency. Results depend on the benchmark environment and workload.

## Deployment Architecture

The deployed application uses a free-tier cloud architecture:

| Component | Platform |
|---|---|
| Frontend | Vercel |
| Backend API | Render |
| PostgreSQL database | Neon |
| LLM inference | Google Gemini API |

### Live deployment

- Frontend: https://nexusai-frontend-zeta.vercel.app/
- Backend: https://nexusai-backend-wd2b.onrender.com

The backend uses a lightweight cloud dependency set and a Docker image running as a non-root user.

The local development environment remains independently configured to use Ollama and local PostgreSQL.

### Current deployment limitations

- Render's free tier can sleep after inactivity, resulting in cold starts.
- Gemini free-tier inference can have high latency and occasional timeouts.
- The production RAG database currently has no indexed documents.
- Production document ingestion and destructive index operations are disabled.
- Production agent workflows have not yet been fully validated end to end.
- CI/CD automation and extended production monitoring remain deferred.

## Security and Operational Controls

- Environment-based configuration.
- Production validation of database and CORS settings.
- API rate limiting across key endpoints.
- Production restrictions on ingestion and destructive operations.
- Non-root Docker container execution.
- Health, liveness, and readiness checks.
- Secrets excluded from version control.

## Known Limitations

NexusAI is an evolving portfolio project. Its local development capabilities are broader than the currently validated production feature set.

In particular:
- Production RAG retrieval against a populated knowledge base remains unverified.
- Agent execution can experience inference-provider timeouts.
- Free-tier infrastructure has latency and availability constraints.
- Extended production validation and automated CI/CD are future improvements.

## Roadmap

The project roadmap covered:

- RAG foundations and advanced retrieval.
- Next.js frontend development.
- Agentic AI and LangGraph orchestration.
- Production engineering and cloud deployment.
- Documentation and portfolio preparation.

Extended CI/CD and production monitoring work was deferred.

## License

See [LICENSE](LICENSE) for details.