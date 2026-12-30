# NexusAI — System Architecture

## 1. Introduction

NexusAI is a full-stack Agentic Retrieval-Augmented Generation (RAG) and AI automation platform.

It combines conversational AI, document-grounded question answering, hybrid information retrieval, context optimization, and tool-using agents within a web application.

The system is designed around modular backend services, configurable AI providers, PostgreSQL-based persistence, and a Next.js frontend.

This document describes the implemented architecture and distinguishes local development capabilities from the currently validated production deployment.

## 2. High-Level Architecture

The application consists of five primary layers:

1. **Presentation:** Next.js frontend built with React and TypeScript.
2. **API:** FastAPI application exposing chat, RAG, agent, and health endpoints.
3. **AI orchestration:** LLM services, RAG pipeline, and agent execution engines.
4. **Persistence:** PostgreSQL, pgvector, full-text search, and LangGraph checkpoint storage.
5. **Infrastructure:** Docker-based backend packaging and cloud deployment services.

### Architecture diagram

```mermaid
flowchart TB
    USER[User]

    subgraph FRONTEND[Presentation Layer]
        UI[Next.js Frontend]
        CHATUI[Conversational Interface]
        RAGUI[Document and RAG Interface]
        AGENTUI[Agent Interface]
    end

    subgraph BACKEND[FastAPI Backend]
        API[REST API]

        CHAT[Chat Service]
        RAG[RAG Pipeline]
        AGENT[Agent API]

        CONFIG[Configuration and Provider Management]
        HEALTH[Health Checks and Rate Limiting]
    end

    subgraph AI[AI Processing Layer]
        LLM[LLM Service]
        EMB[Embedding Service]

        RETRIEVAL[Hybrid Retrieval]
        RERANK[Optional Reranking]
        CONTEXT[Context Optimization]

        GRAPH[LangGraph / Custom Agent]
        TOOLS[Tool Execution and Validation]
        HITL[Human Approval Workflow]
    end

    subgraph DATA[Persistence Layer]
        PG[(PostgreSQL)]
        VECTOR[pgvector]
        FTS[PostgreSQL Full-Text Search]
        CHECKPOINT[Agent Checkpoints]
        MEMORY[Conversation Data]
    end

    subgraph PROVIDERS[Inference Providers]
        OLLAMA[Ollama]
        OPENAI[OpenAI]
        GEMINI[Google Gemini]
    end

    USER --> UI
    UI --> CHATUI
    UI --> RAGUI
    UI --> AGENTUI

    CHATUI --> API
    RAGUI --> API
    AGENTUI --> API

    API --> CHAT
    API --> RAG
    API --> AGENT

    API --> CONFIG
    API --> HEALTH

    CHAT --> LLM
    RAG --> RETRIEVAL
    RAG --> EMB
    RETRIEVAL --> VECTOR
    RETRIEVAL --> FTS
    RETRIEVAL --> RERANK
    RERANK --> CONTEXT
    CONTEXT --> LLM

    AGENT --> GRAPH
    GRAPH --> TOOLS
    GRAPH --> HITL
    GRAPH --> CHECKPOINT
    GRAPH --> MEMORY

    VECTOR --> PG
    FTS --> PG
    CHECKPOINT --> PG
    MEMORY --> PG

    LLM --> OLLAMA
    LLM --> OPENAI
    LLM --> GEMINI
    EMB --> OLLAMA
    EMB --> OPENAI
    EMB --> GEMINI
```

## 3. Frontend Architecture

**Technology:** Next.js 16, React 19, TypeScript, Tailwind CSS, shadcn/ui.

The frontend provides a unified interface for interacting with the platform.

Primary responsibilities:

- Conversational AI interactions.
- Document and knowledge-base workflows.
- RAG query execution.
- Agent execution and approval interactions.
- Displaying responses, execution information, and application status.

The frontend communicates with the backend through a centralized API client.

The backend URL is configurable through:

`NEXT_PUBLIC_API_URL`

This allows the same frontend application to communicate with a local backend or the deployed cloud API.

## 4. Backend Architecture

**Technology:** Python 3.13, FastAPI, Pydantic.

The backend separates API routing, application services, AI orchestration, and persistence responsibilities.

### Core modules

| Module | Responsibility |
|---|---|
| `backend/app/api/` | HTTP endpoints for chat, RAG, and agents |
| `backend/app/core/` | Configuration, health checks, and operational controls |
| `backend/app/agents/` | Agent execution, tools, graph orchestration, and approvals |
| `backend/app/rag/` | Retrieval, reranking, query processing, and context optimization |
| `backend/app/services/` | LLM, embedding, and application services |
| `backend/app/database/` | Database connectivity and persistence infrastructure |
| `backend/app/repositories/` | Data access and persistence abstractions |
| `backend/app/models/` | Application data models |

### API surface

| Method | Endpoint | Responsibility |
|---|---|---|
| GET | `/health` | Overall application health |
| GET | `/health/live` | Liveness check |
| GET | `/health/ready` | Dependency readiness |
| POST | `/api/v1/chat` | Conversational AI |
| POST | `/api/v1/rag/ingest` | Document ingestion |
| POST | `/api/v1/rag/query` | RAG question answering |
| GET | `/api/v1/rag/stats` | Knowledge-base statistics |
| GET | `/api/v1/rag/documents` | Document listing |
| POST | `/api/v1/agent/query` | Agent execution |
| POST | `/api/v1/agent/approval` | Human approval decisions |

The API also exposes document and index deletion operations. These destructive operations are restricted in production.

## 5. Retrieval-Augmented Generation Architecture

The RAG subsystem transforms uploaded documents into searchable knowledge and uses retrieved evidence to ground generated answers.

### 5.1 Document ingestion

Supported formats:

- PDF
- TXT
- DOCX

The ingestion workflow includes:

1. File validation and extraction.
2. Text normalization.
3. Recursive and token-aware chunking.
4. Metadata association.
5. Content hashing and duplicate detection.
6. Embedding generation.
7. Persistent storage in PostgreSQL with pgvector.

Document metadata supports filtering and temporal retrieval, including effective-date information.

### 5.2 Retrieval pipeline

NexusAI implements multiple retrieval strategies:

- **Dense retrieval:** Semantic similarity using vector embeddings.
- **Sparse retrieval:** PostgreSQL full-text search and BM25.
- **Hybrid retrieval:** Combines retrieval signals using Reciprocal Rank Fusion (RRF).
- **Reranking:** Optional cross-encoder reranking of retrieved candidates.

The pipeline also supports query rewriting, decomposition, and retrieval routing.

### 5.3 Context optimization

Retrieved evidence is optimized before being passed to the language model.

The optimization stages include:

- Token-budget enforcement.
- Context deduplication.
- Optional context compression.
- Evidence preservation.
- Context coverage evaluation.

The configured context budget helps prevent oversized prompts while retaining relevant evidence.

### 5.4 Answer generation and validation

The LLM generates an answer using the optimized retrieval context.

Citation validation and evidence requirements help ensure that answers are grounded in retrieved information.

The pipeline includes validation and retry mechanisms for citation-related failures.

### RAG data flow

```mermaid
flowchart TD
    A[Document Upload] --> B[File Validation]
    B --> C[Text Extraction]
    C --> D[Recursive and Token-Aware Chunking]
    D --> E[Metadata and Deduplication]
    E --> F[Embedding Generation]
    F --> G[(PostgreSQL + pgvector)]

    Q[User Question] --> T[Query Transformation]
    T --> R[Dense and Sparse Retrieval]
    R --> H[Hybrid Fusion using RRF]
    H --> X[Optional Reranking]
    X --> O[Context Optimization]
    O --> L[LLM Answer Generation]
    L --> V[Citation and Evidence Validation]
    V --> OUT[Grounded Answer]
```

## 6. Agentic AI Architecture

NexusAI supports both a custom agent implementation and LangGraph-based orchestration.

The configured agent engine determines which execution implementation is used.

### 6.1 Agent execution

The agent receives a user request and determines whether tools are needed.

The execution framework supports:

- Tool registration and discovery.
- Tool execution and result handling.
- Execution validation.
- Iteration and tool-call limits.
- Response validation and recovery.
- Error handling and execution status tracking.

Implemented tools include calculator and RAG capabilities.

### 6.2 LangGraph orchestration

LangGraph provides graph-based agent execution.

PostgreSQL checkpointing supports persistence of graph execution state and continuation workflows.

This separates agent orchestration from the underlying model provider.

### 6.3 Human-in-the-loop approval

The approval workflow introduces an explicit decision point for operations requiring human authorization.

The workflow supports:

- Waiting for approval.
- Approval and continued execution.
- Rejection.
- Persisted execution state.

### Agent execution flow

```mermaid
flowchart TD
    A[Agent Request] --> B[Initialize Agent State]
    B --> C[LLM Reasoning]
    C --> D{Tool Required?}

    D -->|No| E[Validate Final Answer]
    D -->|Yes| F[Validate Tool Request]

    F --> G{Approval Required?}
    G -->|Yes| H[Await Human Decision]
    H --> I{Approved?}
    I -->|No| J[Reject Execution]
    I -->|Yes| K[Execute Tool]

    G -->|No| K
    K --> L[Process Tool Result]
    L --> M{Continue?}

    M -->|Yes| C
    M -->|No| E

    E --> N[Persist Execution State]
    N --> O[Return Agent Response]
```

## 7. Data and Persistence Architecture

**Primary database:** PostgreSQL 17 with pgvector.

PostgreSQL is used for structured application persistence and retrieval infrastructure.

Key capabilities include:

- Vector storage and similarity search.
- PostgreSQL full-text search.
- Document metadata and registry persistence.
- Conversation-related persistence.
- Agent approval state.
- LangGraph checkpoint persistence.

The database schema evolves through versioned SQL migrations.

The local development environment uses Docker Compose to run PostgreSQL with the pgvector image.

The cloud deployment uses Neon PostgreSQL.

## 8. LLM and Embedding Provider Architecture

NexusAI uses provider abstractions to avoid tightly coupling application logic to one inference platform.

### Supported providers

| Provider | LLM | Embeddings |
|---|---|---|
| Ollama | Supported | Supported |
| OpenAI | Supported | Supported |
| Google Gemini | Supported | Supported |

Chat, agent, and embedding configurations can be managed independently.

This enables local development with Ollama while using hosted inference in cloud environments.

Provider integrations include timeout handling and bounded retries where implemented.

## 9. Deployment Architecture

The deployed application uses a free-tier cloud architecture.

```mermaid
flowchart TB
    USER[User Browser]

    subgraph CLOUD[Cloud Deployment]
        VERCEL[Vercel - Next.js Frontend]
        RENDER[Render - FastAPI Backend]
        NEON[(Neon - PostgreSQL)]
        GEMINI[Google Gemini API]
    end

    USER --> VERCEL
    VERCEL --> RENDER
    RENDER --> NEON
    RENDER --> GEMINI
```

### Deployment components

| Component | Platform | Responsibility |
|---|---|---|
| Frontend | Vercel | Web application hosting |
| Backend | Render | FastAPI service hosting |
| Database | Neon | Managed PostgreSQL |
| Inference | Google Gemini | Cloud LLM and embedding inference |

The backend is packaged using Docker and configured to run as a non-root user.

Cloud dependencies are separated from the heavier local development dependency set.

The local environment remains independent and uses Ollama and local PostgreSQL.

### Deployment constraints

The current deployment uses free-tier services.

Consequently:

- Render may suspend inactive services, causing cold starts.
- Gemini free-tier inference may experience latency and timeouts.
- The production knowledge base currently has no indexed documents.
- Production ingestion and destructive RAG operations are disabled.
- Production agent workflows have not yet been fully validated end to end.

## 10. Security and Operational Controls

Implemented controls include:

- Centralized environment-based configuration.
- Configuration validation.
- Production database and CORS validation.
- API rate limiting across key endpoints.
- Production restrictions on document ingestion and destructive operations.
- Non-root Docker execution.
- Health, liveness, and readiness endpoints.
- Secrets excluded from version control.

The current rate limiter uses in-memory state. It is not a distributed rate-limiting mechanism shared across multiple backend instances.

## 11. Known Limitations and Future Improvements

NexusAI is a portfolio project with a broader local development capability than its currently validated production feature set.

Known limitations:

1. Production RAG retrieval against a populated knowledge base remains unverified.
2. Gemini free-tier inference can cause slow responses and request timeouts.
3. Production agent execution has not been fully validated end to end.
4. Free-tier hosting introduces availability and cold-start constraints.
5. Extended CI/CD automation and production monitoring work were deferred.

Potential future improvements include:

- Distributed rate limiting.
- More comprehensive production agent evaluation.
- Populated production knowledge-base validation.
- Automated deployment pipelines.
- Expanded observability and monitoring.
- Improved inference-provider resilience.

## 12. Summary

NexusAI demonstrates an end-to-end architecture combining modern web development, advanced retrieval systems, LLM provider abstraction, graph-based agent orchestration, human approval workflows, and cloud deployment.

Its design emphasizes modularity, evidence-grounded generation, execution controls, and operational awareness while documenting the distinction between locally implemented capabilities and production-validated behavior.