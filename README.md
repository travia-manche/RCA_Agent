# AI Failure Triage System (AIFT)

A multi-agent pipeline that reads pipeline-run logs from S3, extracts structured
failure information, correlates against historical incidents, reasons about root
cause, and routes a ticket to the owning team.

Built with **LangGraph** for orchestration and the **Anthropic SDK** for model
access (via a thin adapter, so the backend is swappable in one file).

---

## The one design rule

> **Agents do judgment. Code does everything else.**

The LLM is reserved for the four places where judgment is genuinely required:

| Needs an LLM | Does **not** need an LLM |
|---|---|
| Classifying an unfamiliar error into a component | Deciding which node runs next |
| Judging whether incident #4821 is "the same issue" | Querying MySQL |
| Writing the root-cause narrative | Mapping `error_type → team` |
| Writing the ticket description | Deciding *whether* a ticket is warranted |

Every decision turned into a lookup table or SQL predicate is one that costs
nothing, never hallucinates, and is testable with plain unit tests. It is also
why prompt injection is a non-event here: injected text can shape a ticket's
prose, but routing, priority, and the create-vs-suppress decision are computed
in code from validated enum values.

---

## Architecture

```
                      ┌───────────── LangGraph StateGraph ──────────────┐
 S3 (logs) ────────▶  │  [1] Log      [2] Incident    [3] Root    [4]   │ ──▶ Jira /
 run_id, trigger      │  Analysis  ─▶  History     ─▶  Cause   ─▶ Ticket│     ServiceNow
                      └──────┬────────────┬─────────────┬──────────┬────┘
                             │            │             │          │
                      redact+prefilter  MySQL +      RAG: runbooks  routing table
                      (100MB → ~5%)     vector idx   + postmortems  + idempotency
                             │            │             │          │
                      ┌──────┴────────────┴─────────────┴──────────┴────┐
                      │ Checkpointer · Guardrails · Audit trail · Evals  │
                      └──────────────────────┬──────────────────────────┘
                                   [HITL interrupt] ◀── low confidence
```

### Graph topology

Conditional edges, not a supervisor agent. Every branch is a rule you can read
and explain to an on-call engineer at 3am.

```
START → log_analysis ─(no errors)──▶ finalize      (clean run: the common case)
                     ─(failed)─────▶ finalize
                     ─(findings)───▶ incident_history
                                        ↓
                                     root_cause     (skips open-incident recurrences)
                                        ↓
                                   approval_gate ──▶ INTERRUPT (resume with approvals)
                                        ↓
                                     ticketing → finalize → END
```

---

## Quick start

```bash
pip install -e '.[dev]'

# Run against the bundled sample logs — no AWS, no database, no tickets filed.
export ANTHROPIC_API_KEY=sk-ant-...
aift triage 2024-06-12-0300 \
    --local-logs sample_logs \
    --in-memory \
    --seed-incidents evals/golden/incidents.json \
    --dry-run
```

The run stops at the approval gate by design. To review and resume:

```bash
aift approve 2024-06-12-0300 --all
```

### Other commands

```bash
aift config                  # effective configuration, secrets masked
aift init-db                 # print schema DDL (apply via your own migrations)
aift index                   # build retrieval indexes and report sizes
aift backfill-fingerprints   # populate fingerprints on existing incidents
```

---

## Configuration

Three layers, later winning: model defaults → `config/*.yaml` → `AIFT_`
environment variables. Secrets are **only** read from the environment.

| File | Contains |
|---|---|
| `config/settings.yaml` | Models, effort levels, limits, thresholds |
| `config/taxonomy.yaml` | Controlled vocabularies and normalisation aliases |
| `config/routing.yaml` | `error_type → team`, priority rules, suppression |

Override anything with `__` to descend:

```bash
export AIFT_LLM__RCA_EFFORT=max
export AIFT_THRESHOLDS__RCA_AUTO_APPROVE_CONFIDENCE=0.9
export AIFT_SAFETY__REQUIRE_HUMAN_APPROVAL=false
```

Routing and taxonomy live in YAML so they can change without a code review from
someone who knows Python.

---

## Guardrails

Four layers, at boundaries rather than sprinkled through prompts.

**1. Input** — secrets and PII are stripped before any model sees text, with
*typed* placeholders (`<REDACTED:AWS_ACCESS_KEY>`) so the signal that a
credential appeared survives while the value does not. Luhn-checks payment
numbers so ordinary long integers are not eaten; exempts git SHAs and class
paths, which look random but are load-bearing for debugging.

**2. Prompt injection** — log files are untrusted input. Anyone who can get a
string into your logs via an HTTP header or form field can attempt to inject
instructions. Three defenses, weakest to strongest:

- Delimiting and an explicit system-prompt warning
- Pattern detection (flagged as a finding, counted as a metric)
- **Structural powerlessness** — the real defense. Routing and priority are
  computed in code, so injected text has no lever to pull.

**3. Output** — enum coercion, confidence flooring, and **citation
verification**: every `incident_id` and `doc_id` the RCA agent cites is checked
against the real store. A hallucinated id that reaches a ticket produces a
confident, well-written, entirely fictional root cause — the worst failure mode
this system has. Dropped citations reduce confidence proportionally; if *all*
evidence was fabricated, the outcome is forced to `INSUFFICIENT_EVIDENCE`.

**4. Action** — human approval by default, idempotency keys, per-run and
per-hour rate limits with a circuit breaker, and dry-run mode.

---

## Evaluation

```bash
python evals/run_evals.py          # full report
python evals/run_evals.py --ci     # exit non-zero on regression
```

Scored **per node**, because a single end-to-end number tells you the system got
worse without telling you which agent regressed.

Two metrics matter more than raw accuracy, and both counter a failure mode that
naive accuracy actively rewards:

- **Calibration** — a system that is 60% accurate when it claims 0.9 confidence
  is more dangerous than one that is 50% accurate and says so, because
  confidence is what gates auto-approval. Poor calibration means the safety net
  is gone.
- **Abstention** — `INSUFFICIENT_EVIDENCE` is scored as a **pass** when the
  evidence genuinely did not determine the cause. Without this, every round of
  prompt tuning quietly pushes the system toward confident guessing.

The golden set in `evals/golden/cases.json` deliberately includes a case whose
correct answer is "I don't know", and an injection case that must route by its
real error type.

---

## Testing

```bash
pytest                        # full suite
python scripts/run_tests.py   # stdlib-only subset, no dependencies needed
python scripts/devcheck.py    # import check for dependency-free modules
```

A deliberate subset is pure stdlib — the pre-filter, redaction, injection
detection, BM25, rate limiting, and routing — so the cost-critical and
safety-critical algorithms stay testable in a bare interpreter.

**62 tests currently pass.** Several are regression tests for bugs found during
development and are worth knowing about:

- *Retry storms* must collapse into one cluster with an accurate count. The
  first implementation merged every overlapping window, turning 60 occurrences
  into one 257-line excerpt sent to the model verbatim.
- *Trailing cascades* must not split a cluster. Keying on the whole window made
  the last repeat before an unrelated error hash differently, undercounting
  occurrences — and the routing table raises priority on volume.
- *Conversational filler* must not outrank technical terms. "connection pool
  exhausted **what do I do**" once retrieved an unrelated S3 chunk, because
  question words are rare in a technical corpus and BM25 scored them as highly
  discriminative.

---

## Project layout

```
src/aift/
  config.py          settings (YAML + env, secrets from env only)
  taxonomy.py        controlled vocabularies + normalisation
  models.py          typed contracts between agents
  state.py           LangGraph state, reducers for parallel branches
  wiring.py          dependency assembly
  cli.py             command-line interface
  agents/            the four agents
  graph/             nodes + graph assembly
  guardrails/        redaction, injection, validation, limits
  ingestion/         S3 reader + log pre-filter
  rag/               BM25, embeddings, hybrid retriever, two indexes
  storage/           incident repo, idempotency, audit trail, schema.sql
  ticketing/         routing rules + Jira/ServiceNow/memory providers
  llm/               Anthropic adapter + prompts
```

Every store has an in-memory implementation behind the same protocol, which is
what lets the whole pipeline — and the eval harness — run with no database.

---

## Before you trust the output

Three things to check before relying on this in production:

**1. Audit your `resolution_notes`.** If historical incidents record *what
broke* but never *why* or *what fixed it*, the RCA agent has nothing useful to
retrieve and its recommendations will be weak regardless of model quality. This
is the single highest-leverage thing to fix, and it is a data problem, not a
code one.

**2. Run report-only first.** Set `require_human_approval: true` (the default)
and measure the edit rate for two to four weeks. Only then relax auto-approval
for the high-confidence band — and set the threshold from your *measured*
calibration data, not from a guess.

**3. Watch ticket reassignment rate.** It is free ground truth for routing
accuracy, produced by the people who actually know. If 30% of Engineering
tickets bounce to Infra, the routing table is wrong.

---

## Known limitations

- **Log format coverage.** The pre-filter handles common formats (ISO-8601, JVM
  stack traces, Python tracebacks, syslog, Go/Rust panics). Unusual formats need
  patterns added to `ingestion/prefilter.py`; a retention ratio near 1.0 in the
  run report is the signal that a format is unrecognised.
- **Semantic search degrades gracefully, and that degradation is real.** With no
  embedding backend the retriever falls back to BM25 only. Exact error-code
  matching still works well; paraphrase matching is lost.
- **Change-log integration is a stub.** `make_root_cause_node(change_lookup=...)`
  accepts a callable but nothing is wired to a real deploy-tracking system.
  Recent deploys are frequently the most informative input to an analysis, so
  this is the highest-value next integration.
- **The eval harness has eight golden cases.** Enough to catch gross
  regressions, not enough to tune thresholds against. Grow it from production
  runs — the `agent_findings` table is designed to be that source.
