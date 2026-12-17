-- ---------------------------------------------------------------------------
-- AIFT schema
-- ---------------------------------------------------------------------------
-- Three groups of tables:
--
--   1. incidents          - your existing historical incident store, with the
--                           columns AIFT needs added.
--   2. agent_runs / *     - the audit trail. Doubles as the evaluation dataset
--                           and the debugging surface.
--   3. ticket_links       - idempotency. The table that stops a re-run from
--                           filing the same ticket twice.
--
-- MySQL 8.0+ (uses functional indexes and CHECK constraints).
-- ---------------------------------------------------------------------------

-- ---------------------------------------------------------------------------
-- 1. Incidents
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS incidents (
    incident_id       VARCHAR(64)   NOT NULL PRIMARY KEY,
    run_id            VARCHAR(128)  NULL,
    component         VARCHAR(32)   NOT NULL DEFAULT 'UNKNOWN',
    error_code        VARCHAR(128)  NOT NULL DEFAULT 'UNKNOWN',
    error_description TEXT          NOT NULL,

    -- These two columns are what make root-cause analysis useful. An incident
    -- history that records *what broke* but never *why* or *what fixed it*
    -- gives the RCA agent nothing to retrieve, and its recommendations will be
    -- weak no matter which model you point at it. Audit these before relying
    -- on the pipeline - see README "Before you trust the output".
    root_cause        TEXT          NULL,
    resolution_notes  TEXT          NULL,

    status            VARCHAR(32)   NOT NULL DEFAULT 'ONGOING',
    severity          VARCHAR(16)   NULL,
    assignee          VARCHAR(128)  NULL,
    ticket_ref        VARCHAR(128)  NULL,

    -- Normalised hash of the error text. The join key for exact matching, and
    -- the reason an error seen today can match one recorded six months ago.
    fingerprint       VARCHAR(32)   NULL,

    first_seen        DATETIME      NULL,
    last_seen         DATETIME      NULL,
    created_at        DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at        DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP
                                    ON UPDATE CURRENT_TIMESTAMP,

    -- Vector-index freshness. NULL means "never embedded"; a value older than
    -- updated_at means the embedding is stale. The sync job keys off this.
    embedding_synced_at DATETIME    NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Agent 2's exact-match lookup. Composite and ordered to match the query:
-- WHERE error_code = ? AND component = ? [AND status = ?]
CREATE INDEX idx_incidents_exact
    ON incidents (error_code, component, status);

-- Fingerprint matching, the most reliable correlation path.
CREATE INDEX idx_incidents_fingerprint
    ON incidents (fingerprint);

-- Fuzzy match: same component, recent.
CREATE INDEX idx_incidents_component_lastseen
    ON incidents (component, last_seen DESC);

-- Finds incidents needing (re-)embedding.
CREATE INDEX idx_incidents_embedding_sync
    ON incidents (embedding_synced_at, updated_at);


-- ---------------------------------------------------------------------------
-- 2. Audit trail
-- ---------------------------------------------------------------------------
-- One row per triage run. Carries the aggregate outcome and cost.
CREATE TABLE IF NOT EXISTS agent_runs (
    id                BIGINT        NOT NULL AUTO_INCREMENT PRIMARY KEY,
    run_id            VARCHAR(128)  NOT NULL,
    trigger_source    VARCHAR(32)   NOT NULL DEFAULT 'manual',
    started_at        DATETIME      NOT NULL,
    finished_at       DATETIME      NULL,

    extraction_status VARCHAR(32)   NULL,
    findings_count    INT           NOT NULL DEFAULT 0,
    tickets_created   INT           NOT NULL DEFAULT 0,
    terminal_reason   VARCHAR(255)  NULL,

    files_scanned     INT           NOT NULL DEFAULT 0,
    bytes_scanned     BIGINT        NOT NULL DEFAULT 0,

    -- Cost accounting. Per-run token spend is the number that tells you
    -- whether the pre-filter is still doing its job.
    input_tokens          BIGINT    NOT NULL DEFAULT 0,
    output_tokens         BIGINT    NOT NULL DEFAULT 0,
    cache_read_tokens     BIGINT    NOT NULL DEFAULT 0,
    cache_creation_tokens BIGINT    NOT NULL DEFAULT 0,
    model_calls           INT       NOT NULL DEFAULT 0,

    error_count       INT           NOT NULL DEFAULT 0,

    UNIQUE KEY uq_agent_runs_run_id (run_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE INDEX idx_agent_runs_started ON agent_runs (started_at DESC);


-- One row per finding per run. This is the evaluation dataset: every
-- classification, verdict, confidence and human override, queryable.
CREATE TABLE IF NOT EXISTS agent_findings (
    id                BIGINT        NOT NULL AUTO_INCREMENT PRIMARY KEY,
    run_id            VARCHAR(128)  NOT NULL,
    fingerprint       VARCHAR(32)   NOT NULL,

    -- Agent 1
    error_code        VARCHAR(128)  NULL,
    error_type        VARCHAR(32)   NULL,
    component         VARCHAR(32)   NULL,
    severity          VARCHAR(16)   NULL,
    summary           TEXT          NULL,
    occurrence_count  INT           NOT NULL DEFAULT 1,
    extraction_confidence DECIMAL(4,3) NULL,

    -- Agent 2
    recurrence_verdict VARCHAR(32)  NULL,
    matched_incident_ids TEXT       NULL,  -- JSON array

    -- Agent 3
    rca_outcome       VARCHAR(32)   NULL,
    rca_confidence    DECIMAL(4,3)  NULL,
    rca_hypothesis    TEXT          NULL,
    rca_recommendation TEXT         NULL,
    citations_dropped INT           NOT NULL DEFAULT 0,

    -- Agent 4
    ticket_action     VARCHAR(32)   NULL,
    ticket_external_id VARCHAR(128) NULL,
    assigned_team     VARCHAR(64)   NULL,
    priority          VARCHAR(8)    NULL,

    -- Human-in-the-loop. `human_approved` NULL means never reviewed;
    -- `human_edited` is the single most valuable quality signal you have -
    -- it is ground truth, produced for free by the reviewer.
    human_approved    BOOLEAN       NULL,
    human_edited      BOOLEAN       NULL,
    human_notes       TEXT          NULL,

    created_at        DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE KEY uq_findings_run_fingerprint (run_id, fingerprint)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE INDEX idx_findings_run ON agent_findings (run_id);
-- Supports the calibration eval: accuracy bucketed by stated confidence.
CREATE INDEX idx_findings_confidence ON agent_findings (rca_confidence, rca_outcome);


-- ---------------------------------------------------------------------------
-- 3. Idempotency
-- ---------------------------------------------------------------------------
-- The table that prevents duplicate tickets. The UNIQUE constraint on
-- idempotency_key is the actual guarantee: concurrent branches racing to file
-- the same ticket resolve to one INSERT and one caught duplicate-key error.
-- Checking "does a ticket exist?" in application code before inserting is a
-- race; the constraint is not.
CREATE TABLE IF NOT EXISTS ticket_links (
    id                BIGINT        NOT NULL AUTO_INCREMENT PRIMARY KEY,
    idempotency_key   VARCHAR(64)   NOT NULL,
    run_id            VARCHAR(128)  NOT NULL,
    fingerprint       VARCHAR(32)   NOT NULL,
    error_code        VARCHAR(128)  NOT NULL,
    component         VARCHAR(32)   NOT NULL,

    external_id       VARCHAR(128)  NULL,
    external_url      VARCHAR(512)  NULL,
    provider          VARCHAR(32)   NOT NULL DEFAULT 'memory',
    action            VARCHAR(32)   NOT NULL,

    created_at        DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE KEY uq_ticket_idempotency (idempotency_key)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE INDEX idx_ticket_links_run ON ticket_links (run_id);
CREATE INDEX idx_ticket_links_external ON ticket_links (external_id);


-- ---------------------------------------------------------------------------
-- Backfill helper
-- ---------------------------------------------------------------------------
-- Existing incident rows have no fingerprint. Until they do, Agent 2 falls
-- back to the (slower, less precise) exact and semantic paths for them.
-- Run `aift backfill-fingerprints` to populate the column.
