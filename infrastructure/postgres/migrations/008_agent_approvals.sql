CREATE TABLE IF NOT EXISTS agent_approval_executions (
    thread_id UUID PRIMARY KEY,

    session_id UUID NOT NULL
        REFERENCES conversations(id)
        ON DELETE CASCADE,

    session_version INTEGER NOT NULL
        CHECK (session_version >= 0),

    approval_token_hash TEXT NOT NULL,

    memory_context JSONB NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_agent_approvals_session
    ON agent_approval_executions(session_id);