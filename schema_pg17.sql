-- ============================================================================
-- Post-Trade Execution & Bitemporal Reconciliation Sidecar Schema
-- Target engine: PostgreSQL 17 + pgvector + btree_gist (managed DBaaS)
-- Implements: execution timestamp provenance rules, idempotent append-only
--             Class A evidence tables, single-count attribution ledger, and
--             two-tier link ladder + counterparty hierarchy.
-- Date: 2026-12-07
-- NOTE: If running under a restricted DBaaS schema-owner role without
--       database-level CREATE privilege, have a DBA pre-create schema trade_recon
--       and extension btree_gist once; the bootstrap block below detects
--       pre-provisioned objects without requiring database-level CREATE.
--       Validate pgvector extension availability on target host before deploy.
-- ============================================================================

BEGIN;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_namespace WHERE nspname = 'trade_recon') THEN
        CREATE SCHEMA trade_recon;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'btree_gist') THEN
        CREATE EXTENSION btree_gist;
    END IF;
END;
$$;

SET search_path TO trade_recon, public;
-- Uncomment once confirmed available on target PostgreSQL 17 instance:
-- CREATE EXTENSION IF NOT EXISTS vector;

-- ----------------------------------------------------------------------------
-- Immutability guard: block accidental UPDATE/DELETE on Class A evidence rows.
-- Corrections are always inserted as new rows with supersedes_id pointing back.
-- Official records archival detaches whole partitions (DROP/DETACH PARTITION)
-- only when partition_retention_registry.legal_hold = FALSE.
-- ----------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION reject_evidence_mutation()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    RAISE EXCEPTION 'Table % is append-only evidence; insert a superseding row instead of %.',
        TG_TABLE_NAME, TG_OP;
END;
$$;

-- ============================================================================
-- 1. Two-tier counterparty hierarchy (T1 reference data — solves LP vs LLC)
-- ============================================================================

-- Parent / asset-manager group tier (used for candidate chat room recall).
CREATE TABLE IF NOT EXISTS firm_group (
    firm_group_id      TEXT PRIMARY KEY,
    canonical_name     TEXT NOT NULL,
    ultimate_parent_lei CHAR(20),
    source_system      TEXT NOT NULL, -- 'REF_DATA', 'GLEIF', 'OMS_DIRECTORY', 'MANUAL_REVIEW'
    valid_range        TSTZRANGE NOT NULL DEFAULT tstzrange(now(), 'infinity', '[)'),
    recorded_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    notes              TEXT
);

-- Exact legal entity tier (preserves LP vs LLC for booking, reporting, allocations).
CREATE TABLE IF NOT EXISTS legal_entity (
    legal_entity_pk    BIGSERIAL PRIMARY KEY,
    lei                CHAR(20),
    client_ref_id      TEXT,
    bic                TEXT,
    legal_name         TEXT NOT NULL,
    entity_form        TEXT,          -- e.g. 'LP', 'LLC', 'LTD', 'PLC', 'FUND'
    domicile_country   CHAR(2),
    firm_group_id      TEXT NOT NULL REFERENCES firm_group (firm_group_id),
    direct_parent_lei  CHAR(20),
    source_system      TEXT NOT NULL, -- 'REF_DATA', 'GLEIF_L1', 'GLEIF_L2', 'OMS_DIRECTORY'
    source_as_of       DATE NOT NULL,
    valid_range        TSTZRANGE NOT NULL,
    recorded_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT chk_lei_or_client_ref CHECK (lei IS NOT NULL OR client_ref_id IS NOT NULL),
    CONSTRAINT chk_lei_format CHECK (lei IS NULL OR lei ~ '^[A-Z0-9]{20}$'),
    -- Prevent overlapping active records for the same LEI (PG17 temporal rule).
    CONSTRAINT ex_legal_entity_lei_no_overlap
        EXCLUDE USING gist (lei WITH =, valid_range WITH &&)
        WHERE (lei IS NOT NULL),
    CONSTRAINT ex_legal_entity_client_ref_no_overlap
        EXCLUDE USING gist (client_ref_id WITH =, valid_range WITH &&)
        WHERE (client_ref_id IS NOT NULL)
);

CREATE INDEX IF NOT EXISTS idx_legal_entity_group ON legal_entity (firm_group_id);
CREATE INDEX IF NOT EXISTS idx_legal_entity_lei ON legal_entity (lei) WHERE lei IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_legal_entity_client_ref ON legal_entity (client_ref_id) WHERE client_ref_id IS NOT NULL;

-- Maps Bloomberg sender_firm strings / firm numbers / email domains to parent group.
CREATE TABLE IF NOT EXISTS bbg_firm_alias (
    alias_pk           BIGSERIAL PRIMARY KEY,
    alias_kind         TEXT NOT NULL CHECK (alias_kind IN (
                           'BBG_FIRM_ID', 'BBG_SENDER_FIRM', 'BBG_USER_UUID',
                           'EMAIL_DOMAIN', 'ROOM_BILATERAL_OVERRIDE', 'MANUAL_ALIAS'
                       )),
    alias_value_norm   TEXT NOT NULL, -- lowercased, trimmed normalized token
    alias_value_raw    TEXT NOT NULL,
    firm_group_id      TEXT NOT NULL REFERENCES firm_group (firm_group_id),
    legal_entity_pk    BIGINT REFERENCES legal_entity (legal_entity_pk),
    confidence         NUMERIC(4,3) NOT NULL CHECK (confidence > 0 AND confidence <= 1),
    approved_by        TEXT NOT NULL,
    valid_range        TSTZRANGE NOT NULL DEFAULT tstzrange(now(), 'infinity', '[)'),
    recorded_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT ex_bbg_alias_no_overlap
        EXCLUDE USING gist (alias_kind WITH =, alias_value_norm WITH =, valid_range WITH &&)
);

CREATE INDEX IF NOT EXISTS idx_bbg_alias_lookup ON bbg_firm_alias (alias_kind, alias_value_norm);

-- Exception queue so newly onboarded counterparties never fail silently.
CREATE TABLE IF NOT EXISTS unmapped_firm_queue (
    queue_id           BIGSERIAL PRIMARY KEY,
    alias_kind         TEXT NOT NULL,
    alias_value_norm   TEXT NOT NULL,
    alias_value_raw    TEXT NOT NULL,
    sample_room_id     TEXT,
    sample_desk        TEXT,
    first_seen_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    occurrence_count   BIGINT NOT NULL DEFAULT 1,
    status             TEXT NOT NULL DEFAULT 'OPEN'
                       CHECK (status IN ('OPEN', 'MAPPED', 'IGNORED_INTERNAL', 'IGNORED_NOISE')),
    resolved_by        TEXT,
    resolved_at        TIMESTAMPTZ,
    resolved_group_id  TEXT REFERENCES firm_group (firm_group_id),
    CONSTRAINT uq_unmapped_alias UNIQUE (alias_kind, alias_value_norm)
);

-- Deadlock-free sorted batch upsert helper for concurrent ingestion workers.
-- Always locks (alias_kind, alias_value_norm) in deterministic lexicographical order.
CREATE OR REPLACE FUNCTION upsert_unmapped_firm_batch(
    p_alias_kinds      TEXT[],
    p_values_norm      TEXT[],
    p_values_raw       TEXT[],
    p_sample_rooms     TEXT[],
    p_sample_desks     TEXT[],
    p_delta_counts     BIGINT[]
)
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
    v_upserted INTEGER := 0;
BEGIN
    WITH incoming AS (
        SELECT
            u.alias_kind,
            u.alias_value_norm,
            MIN(u.alias_value_raw) AS alias_value_raw,
            MIN(u.sample_room_id)  AS sample_room_id,
            MIN(u.sample_desk)     AS sample_desk,
            SUM(GREATEST(1, COALESCE(u.delta_count, 1)))::BIGINT AS total_delta
        FROM UNNEST(
            p_alias_kinds, p_values_norm, p_values_raw,
            p_sample_rooms, p_sample_desks, p_delta_counts
        ) AS u(alias_kind, alias_value_norm, alias_value_raw, sample_room_id, sample_desk, delta_count)
        WHERE u.alias_kind IS NOT NULL AND u.alias_value_norm IS NOT NULL AND u.alias_value_norm <> ''
        GROUP BY u.alias_kind, u.alias_value_norm
        ORDER BY u.alias_kind ASC, u.alias_value_norm ASC
    ),
    applied AS (
        INSERT INTO trade_recon.unmapped_firm_queue (
            alias_kind, alias_value_norm, alias_value_raw,
            sample_room_id, sample_desk, occurrence_count
        )
        SELECT
            alias_kind, alias_value_norm, alias_value_raw,
            sample_room_id, sample_desk, total_delta
        FROM incoming
        ORDER BY alias_kind ASC, alias_value_norm ASC
        ON CONFLICT (alias_kind, alias_value_norm) DO UPDATE
            SET occurrence_count = trade_recon.unmapped_firm_queue.occurrence_count + EXCLUDED.occurrence_count,
                last_seen_at     = now()
        RETURNING 1
    )
    SELECT COUNT(*)::INTEGER INTO v_upserted FROM applied;
    RETURN v_upserted;
END;
$$;

-- ============================================================================
-- 2. Room metadata & capture health (supports persistent vs transient + 1-sided guard)
-- ============================================================================

CREATE TABLE IF NOT EXISTS room_capture_health (
    room_health_pk     BIGSERIAL PRIMARY KEY,
    source_channel     TEXT NOT NULL CHECK (source_channel IN ('BBG_IB', 'EMAIL', 'ICE', 'IPC', 'REUTERS')),
    room_id            TEXT NOT NULL,
    room_type          TEXT NOT NULL CHECK (room_type IN ('PERSISTENT', 'TRANSIENT', 'UNKNOWN')),
    capture_origin     TEXT NOT NULL, -- 'CHAT_CONNECTOR', 'ARCHIVE_STORE', 'GATEWAY_CAPTURE'
    capture_started_at TIMESTAMPTZ NOT NULL,
    last_event_at      TIMESTAMPTZ,
    has_internal_side  BOOLEAN NOT NULL DEFAULT FALSE,
    has_external_side  BOOLEAN NOT NULL DEFAULT FALSE,
    capture_status     TEXT GENERATED ALWAYS AS (
        CASE
            WHEN has_internal_side AND has_external_side THEN 'TWO_SIDED'
            WHEN has_internal_side OR has_external_side  THEN 'ONE_SIDED'
            ELSE 'EMPTY'
        END
    ) STORED,
    primary_firm_group TEXT REFERENCES firm_group (firm_group_id),
    valid_range        TSTZRANGE NOT NULL DEFAULT tstzrange(now(), 'infinity', '[)'),
    recorded_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_room_health_room ON room_capture_health (source_channel, room_id);

-- Versioned participant membership (from BBGIB/V1/ROOM/*/MEMBERSHIP).
CREATE TABLE IF NOT EXISTS room_participant (
    participant_pk     BIGSERIAL PRIMARY KEY,
    room_id            TEXT NOT NULL,
    user_id            TEXT NOT NULL, -- Bloomberg UUID or internal ID
    is_internal        BOOLEAN NOT NULL,
    sender_firm_raw    TEXT,
    firm_group_id      TEXT REFERENCES firm_group (firm_group_id),
    membership_range   TSTZRANGE NOT NULL,
    recorded_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    idempotency_key    TEXT NOT NULL UNIQUE
);

CREATE INDEX IF NOT EXISTS idx_room_participant_user ON room_participant (user_id, is_internal);
CREATE INDEX IF NOT EXISTS idx_room_participant_firm ON room_participant (firm_group_id) WHERE firm_group_id IS NOT NULL;

-- ============================================================================
-- 3. Regulatory reporting deadline rules (versioned with history)
-- ============================================================================

CREATE TABLE IF NOT EXISTS deadline_rule (
    rule_id            TEXT PRIMARY KEY,
    regime             TEXT NOT NULL, -- 'CFTC_NFA', 'UK_EMIR', 'UK_MIFIR_FCA', 'EU_MIFIR', 'FINRA_TRACE', 'CA_TR_RULE'
    asset_class        TEXT NOT NULL, -- 'RATES', 'CREDIT', 'FX', 'COMMODITIES', 'REPO', 'EQUITIES'
    product_scope      TEXT NOT NULL,
    booking_entity     TEXT,
    deadline_seconds   INTEGER NOT NULL CHECK (deadline_seconds > 0),
    clock_start_basis  TEXT NOT NULL, -- 'CHAT_AGREEMENT', 'EXECUTION_SYSTEM', 'ALLOCATION'
    rule_citation      TEXT NOT NULL, -- e.g. 'FINRA Rule 6730', 'EU RTS 2 Art 7'
    approved_by        TEXT NOT NULL, -- Compliance approver
    effective_range    TSTZRANGE NOT NULL,
    recorded_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ============================================================================
-- 4. Append-only bitemporal evidence tables (Class A immutable evidence)
-- ============================================================================

-- Raw captured messages, partitioned monthly on event_time for clean retention.
CREATE TABLE IF NOT EXISTS message (
    message_pk         BIGINT GENERATED ALWAYS AS IDENTITY,
    idempotency_key    TEXT NOT NULL,     -- e.g. source_channel || ':' || room_id || ':' || post_id
    source_channel     TEXT NOT NULL,
    capture_origin     TEXT NOT NULL,     -- 'CHAT_CONNECTOR', 'ARCHIVE_STORE'
    source_event_id    TEXT NOT NULL,     -- chat eventId / postId
    room_id            TEXT NOT NULL,
    room_type          TEXT NOT NULL DEFAULT 'UNKNOWN'
                       CHECK (room_type IN ('PERSISTENT', 'TRANSIENT', 'UNKNOWN')),
    sender_id          TEXT NOT NULL,
    sender_is_internal BOOLEAN NOT NULL,
    sender_firm_raw    TEXT,
    firm_group_id      TEXT REFERENCES firm_group (firm_group_id),
    body_text          TEXT NOT NULL,
    body_sha256        CHAR(64) NOT NULL,
    has_attachment     BOOLEAN NOT NULL DEFAULT FALSE,
    attachment_ref     TEXT,              -- object-store key when > 1MB
    event_time         TIMESTAMPTZ NOT NULL, -- valid time from source clock (UTC)
    source_clock       TEXT NOT NULL,        -- e.g. 'CHAT_SERVER_CLOCK'
    source_precision   TEXT NOT NULL DEFAULT 'MILLISECOND',
    recorded_at        TIMESTAMPTZ NOT NULL DEFAULT now(), -- transaction time (UTC)
    ad_group_scope     TEXT NOT NULL,        -- mandatory entitlement scope tag
    PRIMARY KEY (event_time, message_pk),
    UNIQUE (event_time, idempotency_key)
) PARTITION BY RANGE (event_time);

-- Starter partitions (create future months via create_monthly_partition() DBA job).
-- Leaf partitions tune insert-triggered autovacuum so append-only Visibility Map bits settle rapidly for Index-Only Scans.
CREATE TABLE IF NOT EXISTS message_2026_12 PARTITION OF message
    FOR VALUES FROM ('2026-12-01 00:00:00+00') TO ('2027-01-01 00:00:00+00')
    WITH (autovacuum_vacuum_insert_scale_factor = 0.02, autovacuum_vacuum_insert_threshold = 500);
CREATE TABLE IF NOT EXISTS message_2027_01 PARTITION OF message
    FOR VALUES FROM ('2027-01-01 00:00:00+00') TO ('2027-02-01 00:00:00+00')
    WITH (autovacuum_vacuum_insert_scale_factor = 0.02, autovacuum_vacuum_insert_threshold = 500);
CREATE TABLE IF NOT EXISTS message_2027_02 PARTITION OF message
    FOR VALUES FROM ('2027-02-01 00:00:00+00') TO ('2027-03-01 00:00:00+00')
    WITH (autovacuum_vacuum_insert_scale_factor = 0.02, autovacuum_vacuum_insert_threshold = 500);
CREATE TABLE IF NOT EXISTS message_2027_03 PARTITION OF message
    FOR VALUES FROM ('2027-03-01 00:00:00+00') TO ('2027-04-01 00:00:00+00')
    WITH (autovacuum_vacuum_insert_scale_factor = 0.02, autovacuum_vacuum_insert_threshold = 500);

CREATE INDEX IF NOT EXISTS idx_message_room_time ON message (room_id, event_time);
CREATE INDEX IF NOT EXISTS idx_message_sender_time ON message (sender_id, event_time);
CREATE INDEX IF NOT EXISTS idx_message_group_time ON message (firm_group_id, event_time) WHERE firm_group_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_message_event_id ON message (source_event_id);

-- Retention & legal-hold registry (replaces blind TTL timers).
CREATE TABLE IF NOT EXISTS partition_retention_registry (
    table_name         TEXT NOT NULL,
    partition_name     TEXT NOT NULL,
    period_start       DATE NOT NULL,
    period_end         DATE NOT NULL,
    min_retain_until   DATE NOT NULL,
    max_retain_until   DATE,             -- set by Records Management policy
    legal_hold         BOOLEAN NOT NULL DEFAULT FALSE,
    legal_hold_reason  TEXT,
    legal_hold_owner   TEXT,
    archived_at        TIMESTAMPTZ,
    archived_by        TEXT,
    PRIMARY KEY (table_name, partition_name)
);

-- Generalized monthly partition provisioner for append-only Class A partitioned tables
-- ('message' and 'execution_event'). Attaches leaf insert-autovacuum tuning, child BEFORE TRUNCATE
-- immutability trigger, and partition_retention_registry legal-hold metadata automatically.
CREATE OR REPLACE FUNCTION create_monthly_partition(
    p_parent_table     TEXT,
    p_year             INTEGER,
    p_month            INTEGER,
    p_min_retain_years INTEGER DEFAULT 7
)
RETURNS TEXT
LANGUAGE plpgsql
AS $$
DECLARE
    v_start     TIMESTAMPTZ;
    v_end       TIMESTAMPTZ;
    v_part_name TEXT;
BEGIN
    IF p_parent_table NOT IN ('message', 'execution_event') THEN
        RAISE EXCEPTION 'Unsupported partitioned Class A parent table: %', p_parent_table;
    END IF;
    IF p_month < 1 OR p_month > 12 OR p_year < 2000 OR p_year > 2100 THEN
        RAISE EXCEPTION 'Invalid partition year/month: %-%', p_year, p_month;
    END IF;
    v_start := make_timestamptz(p_year, p_month, 1, 0, 0, 0, 'UTC');
    v_end   := v_start + INTERVAL '1 month';
    v_part_name := format('%s_%s_%s', p_parent_table, to_char(v_start, 'YYYY'), to_char(v_start, 'MM'));

    EXECUTE format(
        'CREATE TABLE IF NOT EXISTS trade_recon.%I PARTITION OF trade_recon.%I '
        'FOR VALUES FROM (%L) TO (%L) '
        'WITH (autovacuum_vacuum_insert_scale_factor = 0.02, autovacuum_vacuum_insert_threshold = 500)',
        v_part_name, p_parent_table, v_start, v_end
    );
    EXECUTE format('DROP TRIGGER IF EXISTS trg_no_truncate_%I ON trade_recon.%I', v_part_name, v_part_name);
    EXECUTE format(
        'CREATE TRIGGER trg_no_truncate_%I BEFORE TRUNCATE ON trade_recon.%I '
        'FOR EACH STATEMENT EXECUTE FUNCTION trade_recon.reject_evidence_mutation()',
        v_part_name, v_part_name
    );

    INSERT INTO trade_recon.partition_retention_registry (
        table_name, partition_name, period_start, period_end, min_retain_until
    )
    VALUES (
        p_parent_table,
        v_part_name,
        v_start::DATE,
        v_end::DATE,
        (v_end::DATE + make_interval(years => GREATEST(1, p_min_retain_years)))::DATE
    )
    ON CONFLICT (table_name, partition_name) DO NOTHING;

    RETURN v_part_name;
END;
$$;

-- Backward-compatible wrapper for message partition provisioning.
CREATE OR REPLACE FUNCTION create_monthly_message_partition(
    p_year             INTEGER,
    p_month            INTEGER,
    p_min_retain_years INTEGER DEFAULT 7
)
RETURNS TEXT
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN trade_recon.create_monthly_partition('message', p_year, p_month, p_min_retain_years);
END;
$$;

-- Managed DBaaS legal-hold partition archival gate (works without superuser EVENT TRIGGER).
-- Direct PUBLIC execution is revoked below; grant EXECUTE solely to the dedicated archival role.
CREATE OR REPLACE FUNCTION detach_expired_partition(
    p_parent_table   TEXT,
    p_partition_name TEXT,
    p_actor          TEXT DEFAULT NULL
)
RETURNS VOID
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = trade_recon, pg_catalog
AS $$
DECLARE
    v_reg   trade_recon.partition_retention_registry%ROWTYPE;
    v_actor TEXT := COALESCE(NULLIF(btrim(p_actor), ''), session_user);
BEGIN
    IF p_parent_table !~ '^[a-z_][a-z0-9_]*$' OR p_partition_name !~ '^[a-z_][a-z0-9_]*$' THEN
        RAISE EXCEPTION 'Unsafe table or partition identifier: %.%', p_parent_table, p_partition_name;
    END IF;

    SELECT *
      INTO v_reg
      FROM trade_recon.partition_retention_registry
     WHERE table_name = p_parent_table
       AND partition_name = p_partition_name
       FOR UPDATE;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Partition %.% is not registered in partition_retention_registry.',
            p_parent_table, p_partition_name;
    END IF;

    IF v_reg.legal_hold THEN
        RAISE EXCEPTION 'Cannot detach %.%: active legal_hold = TRUE (owner: %, reason: %).',
            p_parent_table, p_partition_name,
            COALESCE(v_reg.legal_hold_owner, 'unspecified'),
            COALESCE(v_reg.legal_hold_reason, 'unspecified');
    END IF;

    IF CURRENT_DATE < v_reg.min_retain_until THEN
        RAISE EXCEPTION 'Cannot detach %.% before min_retain_until (%).',
            p_parent_table, p_partition_name, v_reg.min_retain_until;
    END IF;

    IF v_reg.max_retain_until IS NULL OR CURRENT_DATE < v_reg.max_retain_until THEN
        RAISE EXCEPTION 'Cannot detach %.%: max_retain_until (%) not yet reached.',
            p_parent_table, p_partition_name, COALESCE(v_reg.max_retain_until::TEXT, 'NULL');
    END IF;

    IF v_reg.archived_at IS NOT NULL THEN
        RAISE EXCEPTION 'Partition %.% was already detached at % by %.',
            p_parent_table, p_partition_name, v_reg.archived_at, COALESCE(v_reg.archived_by, 'unknown');
    END IF;

    EXECUTE format(
        'ALTER TABLE trade_recon.%I DETACH PARTITION trade_recon.%I',
        p_parent_table, p_partition_name
    );

    UPDATE trade_recon.partition_retention_registry
       SET archived_at = now(),
           archived_by = v_actor
     WHERE table_name = p_parent_table
       AND partition_name = p_partition_name;
END;
$$;

REVOKE ALL ON FUNCTION detach_expired_partition(TEXT, TEXT, TEXT) FROM PUBLIC;

-- Structured inquiries (deduplicated RFQs with revision + supersession chain).
CREATE TABLE IF NOT EXISTS inquiry (
    inquiry_row_id     BIGSERIAL PRIMARY KEY,
    inquiry_id         TEXT NOT NULL,    -- stable across revisions
    revision           INTEGER NOT NULL CHECK (revision >= 1),
    supersedes_row_id  BIGINT REFERENCES inquiry (inquiry_row_id),
    flow_id            TEXT NOT NULL,
    desk_id            TEXT NOT NULL,
    ad_group_scope     TEXT NOT NULL,    -- mandatory entitlement scope tag
    parse_origin       TEXT NOT NULL CHECK (parse_origin IN ('LIVE', 'MANUAL_REPARSE', 'LATE_REPAIR', 'SHADOW')),
    source_event_id    TEXT NOT NULL,
    room_id            TEXT NOT NULL,
    correlation_id     TEXT NOT NULL,
    firm_group_id      TEXT REFERENCES firm_group (firm_group_id),
    legal_entity_pk    BIGINT REFERENCES legal_entity (legal_entity_pk),
    raw_identifier     TEXT,
    resolved_isin      CHAR(12),
    isin_source        TEXT,             -- 'SECURITY_MASTER', 'EXACT_ISIN', 'UNMAPPED'
    side               TEXT CHECK (side IN ('BUY', 'SELL', 'TWO_WAY', 'UNKNOWN')),
    notional           NUMERIC(24,4),
    currency           CHAR(3),
    status             TEXT NOT NULL CHECK (status IN (
                           'OPEN', 'AMEND_ACCEPTED', 'RETIRED', 'WITHDRAWN',
                           'PROVISIONAL_DONE', 'JOINED', 'FINAL', 'UNMATCHED',
                           'DECLINED_AWAY', 'OUTCOME_UNKNOWN'
                       )),
    payload_json       JSONB NOT NULL,
    parser_version     TEXT NOT NULL,
    event_time         TIMESTAMPTZ NOT NULL,
    recorded_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    idempotency_key    TEXT NOT NULL UNIQUE,
    UNIQUE (inquiry_id, revision)
);

CREATE INDEX IF NOT EXISTS idx_inquiry_desk_time ON inquiry (desk_id, event_time);
CREATE INDEX IF NOT EXISTS idx_inquiry_corr ON inquiry (correlation_id);
CREATE INDEX IF NOT EXISTS idx_inquiry_room ON inquiry (room_id, event_time);
CREATE UNIQUE INDEX IF NOT EXISTS uq_inquiry_supersedes
    ON inquiry (supersedes_row_id) INCLUDE (recorded_at)
    WHERE supersedes_row_id IS NOT NULL;

-- Quote events (suggestion views, pricer submissions, sent/edited quotes).
CREATE TABLE IF NOT EXISTS quote_event (
    quote_event_id     BIGSERIAL PRIMARY KEY,
    inquiry_id         TEXT NOT NULL,
    correlation_id     TEXT NOT NULL,
    event_kind         TEXT NOT NULL CHECK (event_kind IN (
                           'PRICER_SUBMITTED', 'SUGGESTION_VIEWED', 'SENT_SUGGESTION',
                           'EDITED_SUGGESTION', 'CHAT_MANUAL_QUOTE'
                       )),
    source_system      TEXT NOT NULL,    -- e.g. 'PRICER_CORE', 'QUOTE_ASSISTANT', 'FX_OPTIONS'
    actor_user_id      TEXT,
    was_edited         BOOLEAN NOT NULL DEFAULT FALSE,
    pricer_value       NUMERIC(20,8),    -- structured numeric quote value
    sent_value         NUMERIC(20,8),
    price_unit         TEXT,             -- 'PCT', 'BPS', 'PRICE', 'SPREAD'
    raw_formatted_text TEXT,
    snapshot_id        TEXT,
    event_time         TIMESTAMPTZ NOT NULL,
    source_clock       TEXT NOT NULL,
    recorded_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    idempotency_key    TEXT NOT NULL UNIQUE
);

CREATE INDEX IF NOT EXISTS idx_quote_event_inquiry ON quote_event (inquiry_id, event_time);
CREATE INDEX IF NOT EXISTS idx_quote_event_corr ON quote_event (correlation_id);

-- Separate timestamp records with provenance (distinguishes captured vs update-derived OMS timestamps).
-- Partitioned monthly on event_time for O(1) legal-hold-gated 7-year archival parity with message.
-- Note: supersedes_id omits a cross-partition self-FK so cross-month corrections and 7-year
-- DETACH PARTITION operations never deadlock; linear-chain integrity is enforced via uq_exec_event_supersedes.
CREATE TABLE IF NOT EXISTS execution_event (
    exec_event_id      BIGINT GENERATED ALWAYS AS IDENTITY,
    trade_id           TEXT,             -- UTI or source booking trade ID (NULL for provisional chat "done")
    inquiry_id         TEXT,
    correlation_id     TEXT,
    desk_id            TEXT,
    source_system      TEXT NOT NULL,    -- 'CHAT_PARSER', 'OMS_RATES', 'OMS_CREDIT', 'OMS_FX',
                                         -- 'LEGACY_IRS_OMS', 'OMS_EQUITIES', 'TRADE_REPO', 'VOICE_CONFIRM'
    time_kind          TEXT NOT NULL CHECK (time_kind IN (
                           'CHAT_MESSAGE_TS', 'CHAT_STATED_TS', 'TRADE_EXECUTION',
                           'BOOKING_ENTRY', 'LAST_UPDATE', 'REPORT_SUBMITTED', 'REPO_ACK', 'VOICE_CONFIRM'
                       )),
    derivation_method  TEXT NOT NULL CHECK (derivation_method IN (
                           'CAPTURED',            -- machine clock recorded at the event
                           'TYPED',               -- human entered timestamp
                           'DERIVED_FROM_UPDATE', -- inferred from last-updated timestamp column
                           'MODEL_EXTRACTED',     -- extracted from text by model / parser
                           'UNKNOWN'
                       )),
    event_time         TIMESTAMPTZ NOT NULL, -- always normalized to UTC
    original_tz        TEXT NOT NULL,        -- e.g. 'UTC', 'America/New_York', 'Europe/London'
    source_clock       TEXT NOT NULL,
    source_precision   TEXT NOT NULL DEFAULT 'SECOND',
    confidence         NUMERIC(4,3) CHECK (confidence IS NULL OR (confidence >= 0 AND confidence <= 1)),
    evidence_msg_id    TEXT,
    evidence_quote     TEXT,
    supersedes_id      BIGINT,
    source_payload_ref TEXT,
    recorded_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    idempotency_key    TEXT NOT NULL,
    PRIMARY KEY (event_time, exec_event_id),
    UNIQUE (event_time, idempotency_key)
) PARTITION BY RANGE (event_time);

-- Starter execution_event partitions matching message_2026_12..2027_03.
CREATE TABLE IF NOT EXISTS execution_event_2026_12 PARTITION OF execution_event
    FOR VALUES FROM ('2026-12-01 00:00:00+00') TO ('2027-01-01 00:00:00+00')
    WITH (autovacuum_vacuum_insert_scale_factor = 0.02, autovacuum_vacuum_insert_threshold = 500);
CREATE TABLE IF NOT EXISTS execution_event_2027_01 PARTITION OF execution_event
    FOR VALUES FROM ('2027-01-01 00:00:00+00') TO ('2027-02-01 00:00:00+00')
    WITH (autovacuum_vacuum_insert_scale_factor = 0.02, autovacuum_vacuum_insert_threshold = 500);
CREATE TABLE IF NOT EXISTS execution_event_2027_02 PARTITION OF execution_event
    FOR VALUES FROM ('2027-02-01 00:00:00+00') TO ('2027-03-01 00:00:00+00')
    WITH (autovacuum_vacuum_insert_scale_factor = 0.02, autovacuum_vacuum_insert_threshold = 500);
CREATE TABLE IF NOT EXISTS execution_event_2027_03 PARTITION OF execution_event
    FOR VALUES FROM ('2027-03-01 00:00:00+00') TO ('2027-04-01 00:00:00+00')
    WITH (autovacuum_vacuum_insert_scale_factor = 0.02, autovacuum_vacuum_insert_threshold = 500);

-- Register starter partitions for both message and execution_event idempotently.
INSERT INTO partition_retention_registry (
    table_name, partition_name, period_start, period_end, min_retain_until
)
VALUES
    ('message', 'message_2026_12', '2026-12-01', '2027-01-01', '2034-01-01'),
    ('message', 'message_2027_01', '2027-01-01', '2027-02-01', '2034-02-01'),
    ('message', 'message_2027_02', '2027-02-01', '2027-03-01', '2034-03-01'),
    ('message', 'message_2027_03', '2027-03-01', '2027-04-01', '2034-04-01'),
    ('execution_event', 'execution_event_2026_12', '2026-12-01', '2027-01-01', '2034-01-01'),
    ('execution_event', 'execution_event_2027_01', '2027-01-01', '2027-02-01', '2034-02-01'),
    ('execution_event', 'execution_event_2027_02', '2027-02-01', '2027-03-01', '2034-03-01'),
    ('execution_event', 'execution_event_2027_03', '2027-03-01', '2027-04-01', '2034-04-01')
ON CONFLICT (table_name, partition_name) DO NOTHING;

-- Covering Index-Only Scan B-tree, compact BRIN time index, and leading-key supersession anti-join index.
CREATE INDEX IF NOT EXISTS idx_exec_event_trade
    ON execution_event (trade_id, time_kind)
    INCLUDE (event_time, derivation_method, exec_event_id)
    WHERE trade_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_exec_event_inquiry
    ON execution_event (inquiry_id, time_kind)
    WHERE inquiry_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_exec_event_time_brin
    ON execution_event USING brin (event_time) WITH (pages_per_range = 32);
CREATE UNIQUE INDEX IF NOT EXISTS uq_exec_event_supersedes
    ON execution_event (supersedes_id, event_time) INCLUDE (recorded_at)
    WHERE supersedes_id IS NOT NULL;

-- Versioned two-tier trade-to-chat link table.
-- Hard DB invariant: matched rows NEVER auto-promote to 'LINKED' without human acceptance.
CREATE TABLE IF NOT EXISTS trade_chat_link (
    link_id            BIGSERIAL PRIMARY KEY,
    trade_id           TEXT NOT NULL,
    trade_source       TEXT NOT NULL,    -- 'TRADE_REPO', 'INTERNAL_XREF', 'OMS_RATES', 'OMS_CREDIT', 'VOICE_CONFIRM'
    inquiry_id         TEXT,
    room_id            TEXT NOT NULL,
    tier               TEXT NOT NULL CHECK (tier IN ('TIER_1_ID', 'TIER_2_SCORED', 'MANUAL')),
    evidence_label     TEXT NOT NULL CHECK (evidence_label IN ('LINKED', 'MATCHED', 'AMBIGUOUS', 'REJECTED', 'UNKNOWN')),
    method             TEXT NOT NULL,    -- e.g. 'exact_carried_link_id', 'participant_score_v1'
    rule_pack_version  TEXT NOT NULL,
    candidate_set_id   TEXT,
    candidate_rank     INTEGER CHECK (candidate_rank IS NULL OR candidate_rank >= 1),
    collision_count    INTEGER NOT NULL DEFAULT 0 CHECK (collision_count >= 0),
    relative_score     NUMERIC(6,4),
    evidence_spans     JSONB NOT NULL DEFAULT '[]'::jsonb, -- [{message_id, quote, field_matched}]
    assumptions        JSONB NOT NULL DEFAULT '[]'::jsonb,
    constants_ref      TEXT,
    verification_stage TEXT NOT NULL DEFAULT 'OBSERVED'
                       CHECK (verification_stage IN ('OBSERVED', 'CHECKED', 'ACCEPTED', 'REJECTED', 'SUPERSEDED')),
    reviewer_id        TEXT,
    decided_at         TIMESTAMPTZ,
    supersedes_link_id BIGINT REFERENCES trade_chat_link (link_id),
    recorded_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    idempotency_key    TEXT NOT NULL UNIQUE,
    CONSTRAINT chk_no_unreviewed_promotion CHECK (
        evidence_label <> 'LINKED'
        OR tier = 'TIER_1_ID'
        OR (verification_stage = 'ACCEPTED' AND reviewer_id IS NOT NULL AND decided_at IS NOT NULL)
    ),
    CONSTRAINT chk_review_fields_paired CHECK (
        (reviewer_id IS NULL AND decided_at IS NULL)
        OR (reviewer_id IS NOT NULL AND decided_at IS NOT NULL)
    )
) WITH (autovacuum_vacuum_insert_scale_factor = 0.02, autovacuum_vacuum_insert_threshold = 500);

CREATE INDEX IF NOT EXISTS idx_link_trade
    ON trade_chat_link (trade_id, recorded_at DESC)
    INCLUDE (link_id, room_id, evidence_label, verification_stage);
CREATE INDEX IF NOT EXISTS idx_link_inquiry ON trade_chat_link (inquiry_id) WHERE inquiry_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_link_stage ON trade_chat_link (verification_stage, evidence_label);
CREATE UNIQUE INDEX IF NOT EXISTS uq_trade_chat_link_supersedes
    ON trade_chat_link (supersedes_link_id) INCLUDE (recorded_at)
    WHERE supersedes_link_id IS NOT NULL;

-- End-to-end pipeline hop latency table.
CREATE TABLE IF NOT EXISTS hop_event (
    hop_id             BIGSERIAL PRIMARY KEY,
    correlation_id     TEXT NOT NULL,
    hop_name           TEXT NOT NULL CHECK (hop_name IN (
                           'CHAT_SENT', 'PRODUCER_RECEIVED', 'BUS_PUBLISHED',
                           'INGEST_RECEIVED', 'INGEST_PARSED', 'SENT_TO_OMS',
                           'OMS_RECEIVED', 'OMS_PRICED_SENT', 'SUBMISSION_RECEIVED',
                           'SUGGESTION_POSTED', 'SUGGESTION_VIEWED', 'QUOTE_SENT_TO_CHAT'
                       )),
    at_utc             TIMESTAMPTZ NOT NULL,
    clock_source       TEXT NOT NULL,
    otel_trace_id      TEXT,
    recorded_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    idempotency_key    TEXT NOT NULL UNIQUE
);

CREATE INDEX IF NOT EXISTS idx_hop_corr ON hop_event (correlation_id, at_utc);

-- Value ledger attribution table (each trade counted at most once per method version).
-- Separate from supervision delay and exception metrics.
CREATE TABLE IF NOT EXISTS attribution (
    attribution_id     BIGSERIAL PRIMARY KEY,
    trade_id           TEXT NOT NULL,
    method_version     TEXT NOT NULL,
    link_id            BIGINT NOT NULL REFERENCES trade_chat_link (link_id),
    evidence_label     TEXT NOT NULL CHECK (evidence_label IN ('LINKED', 'MATCHED')),
    desk_id            TEXT NOT NULL,
    revenue_basis      TEXT NOT NULL CHECK (revenue_basis IN ('GROSS_SALES_CREDIT', 'NET_REVENUE')),
    booked_revenue_usd NUMERIC(20,4) NOT NULL,
    idea_recorded_at   TIMESTAMPTZ NOT NULL,
    earliest_exec_time TIMESTAMPTZ NOT NULL,
    supersedes_id      BIGINT REFERENCES attribution (attribution_id),
    recorded_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- Proof of order: recorded quote/idea timestamp MUST precede earliest credible execution time.
    CONSTRAINT chk_idea_before_execution CHECK (idea_recorded_at < earliest_exec_time)
);

-- Active (non-superseded) linear-chain uniqueness ensuring single-count attribution under concurrency.
CREATE UNIQUE INDEX IF NOT EXISTS uq_attribution_active_root
    ON attribution (trade_id, method_version)
    WHERE supersedes_id IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS uq_attribution_supersedes
    ON attribution (supersedes_id) INCLUDE (recorded_at)
    WHERE supersedes_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_attribution_trade_method
    ON attribution (trade_id, method_version, recorded_at DESC);

-- Attach immutability triggers (UPDATE, DELETE, and TRUNCATE) to all 7 Class A evidence tables.
-- Note: PG17 cascades FOR EACH ROW triggers (UPDATE/DELETE) from partitioned parent tables to child
-- partitions automatically, whereas FOR EACH STATEMENT triggers (BEFORE TRUNCATE) MUST also be
-- attached directly to every child partition via pg_inherits (and create_monthly_message_partition).
DO $$
DECLARE
    tbl        TEXT;
    child_part TEXT;
BEGIN
    FOREACH tbl IN ARRAY ARRAY[
        'message', 'inquiry', 'quote_event', 'execution_event',
        'trade_chat_link', 'hop_event', 'attribution'
    ]
    LOOP
        EXECUTE format('DROP TRIGGER IF EXISTS trg_no_mutate_%I ON trade_recon.%I', tbl, tbl);
        EXECUTE format(
            'CREATE TRIGGER trg_no_mutate_%I BEFORE UPDATE OR DELETE ON trade_recon.%I '
            'FOR EACH ROW EXECUTE FUNCTION trade_recon.reject_evidence_mutation()',
            tbl, tbl
        );
        EXECUTE format('DROP TRIGGER IF EXISTS trg_no_truncate_%I ON trade_recon.%I', tbl, tbl);
        EXECUTE format(
            'CREATE TRIGGER trg_no_truncate_%I BEFORE TRUNCATE ON trade_recon.%I '
            'FOR EACH STATEMENT EXECUTE FUNCTION trade_recon.reject_evidence_mutation()',
            tbl, tbl
        );

        FOR child_part IN
            SELECT c.relname
              FROM pg_inherits i
              JOIN pg_class p ON p.oid = i.inhparent
              JOIN pg_namespace pn ON pn.oid = p.relnamespace
              JOIN pg_class c ON c.oid = i.inhrelid
              JOIN pg_namespace cn ON cn.oid = c.relnamespace
             WHERE pn.nspname = 'trade_recon'
               AND cn.nspname = 'trade_recon'
               AND p.relname = tbl
        LOOP
            EXECUTE format('DROP TRIGGER IF EXISTS trg_no_truncate_%I ON trade_recon.%I', child_part, child_part);
            EXECUTE format(
                'CREATE TRIGGER trg_no_truncate_%I BEFORE TRUNCATE ON trade_recon.%I '
                'FOR EACH STATEMENT EXECUTE FUNCTION trade_recon.reject_evidence_mutation()',
                child_part, child_part
            );
        END LOOP;
    END LOOP;
END;
$$;

-- ============================================================================
-- 5. Current-view & "as-of" helper views
-- ============================================================================

-- Latest active revision of each trade-to-chat link (never overwrites history).
CREATE OR REPLACE VIEW v_current_trade_chat_link AS
SELECT l.*
FROM trade_chat_link l
WHERE NOT EXISTS (
    SELECT 1
    FROM trade_chat_link newer
    WHERE newer.supersedes_link_id = l.link_id
);

-- Latest active (non-superseded) execution timestamp events.
CREATE OR REPLACE VIEW v_current_execution_event AS
SELECT e.*
FROM execution_event e
WHERE NOT EXISTS (
    SELECT 1
    FROM execution_event newer
    WHERE newer.supersedes_id = e.exec_event_id
);

-- Credible earliest execution time per trade (deprioritizes DERIVED_FROM_UPDATE timestamps).
CREATE OR REPLACE VIEW v_trade_execution_times_ranked AS
SELECT
    trade_id,
    exec_event_id,
    source_system,
    time_kind,
    derivation_method,
    event_time,
    original_tz,
    CASE derivation_method
        WHEN 'CAPTURED'            THEN 1
        WHEN 'MODEL_EXTRACTED'     THEN 2
        WHEN 'TYPED'               THEN 3
        WHEN 'UNKNOWN'             THEN 4
        WHEN 'DERIVED_FROM_UPDATE' THEN 5
    END AS quality_rank,
    recorded_at
FROM v_current_execution_event
WHERE trade_id IS NOT NULL;

-- Supervision booking-delay view (compares chat agreement to booking / trade-repository submission).
CREATE OR REPLACE VIEW v_supervision_delay_summary AS
SELECT
    l.trade_id,
    l.room_id,
    l.evidence_label,
    l.verification_stage,
    MIN(e.event_time) FILTER (WHERE e.time_kind = 'CHAT_MESSAGE_TS')  AS chat_agreed_utc,
    MIN(e.event_time) FILTER (WHERE e.time_kind = 'TRADE_EXECUTION'
                                AND e.derivation_method <> 'DERIVED_FROM_UPDATE') AS sys_exec_utc,
    MIN(e.event_time) FILTER (WHERE e.time_kind = 'TRADE_EXECUTION'
                                AND e.derivation_method = 'DERIVED_FROM_UPDATE')  AS derived_exec_utc,
    MIN(e.event_time) FILTER (WHERE e.time_kind = 'BOOKING_ENTRY')    AS booked_utc,
    MIN(e.event_time) FILTER (WHERE e.time_kind = 'REPORT_SUBMITTED') AS reported_utc,
    MIN(e.event_time) FILTER (WHERE e.time_kind = 'REPO_ACK')         AS repo_ack_utc,
    EXTRACT(EPOCH FROM (
        MIN(e.event_time) FILTER (WHERE e.time_kind = 'BOOKING_ENTRY')
        - MIN(e.event_time) FILTER (WHERE e.time_kind = 'CHAT_MESSAGE_TS')
    )) AS chat_to_book_seconds,
    EXTRACT(EPOCH FROM (
        MIN(e.event_time) FILTER (WHERE e.time_kind = 'REPORT_SUBMITTED')
        - MIN(e.event_time) FILTER (WHERE e.time_kind = 'CHAT_MESSAGE_TS')
    )) AS chat_to_report_seconds
FROM v_current_trade_chat_link l
LEFT JOIN v_current_execution_event e ON e.trade_id = l.trade_id AND e.trade_id IS NOT NULL
GROUP BY l.trade_id, l.room_id, l.evidence_label, l.verification_stage;

COMMIT;

-- ============================================================================
-- Example bitemporal "as-of" query (reproduce a historical ledger snapshot):
--
--   SELECT evidence_label, COUNT(*) AS trade_count, SUM(booked_revenue_usd) AS total_usd
--   FROM trade_recon.attribution a
--   WHERE a.method_version = 'v1.0'
--     AND a.recorded_at <= '2026-12-04 23:59:59+00'
--     AND NOT EXISTS (
--       SELECT 1 FROM trade_recon.attribution s
--       WHERE s.supersedes_id = a.attribution_id
--         AND s.recorded_at <= '2026-12-04 23:59:59+00'
--     )
--   GROUP BY evidence_label;
--
-- ============================================================================
-- PostgreSQL 17 Post-Deploy EXPLAIN (ANALYZE, BUFFERS) Verification Pack:
--
-- 1. Verify Index-Only Anti-Join on v_current_trade_chat_link (uq_trade_chat_link_supersedes):
--   EXPLAIN (ANALYZE, BUFFERS)
--   SELECT * FROM trade_recon.v_current_trade_chat_link WHERE trade_id = 'SAMPLE_UTI_001';
--
-- 2. Verify Supervision Delay Rollup Plan:
--   EXPLAIN (ANALYZE, BUFFERS)
--   SELECT * FROM trade_recon.v_supervision_delay_summary LIMIT 100;
--
-- 3. Verify Index-Only Bitemporal As-Of Anti-Join (uq_attribution_supersedes INCLUDE recorded_at):
--   EXPLAIN (ANALYZE, BUFFERS)
--   SELECT evidence_label, COUNT(*), SUM(booked_revenue_usd)
--   FROM trade_recon.attribution a
--   WHERE a.method_version = 'v1.0'
--     AND a.recorded_at <= now()
--     AND NOT EXISTS (
--       SELECT 1 FROM trade_recon.attribution s
--       WHERE s.supersedes_id = a.attribution_id AND s.recorded_at <= now()
--     )
--   GROUP BY evidence_label;
-- ============================================================================
