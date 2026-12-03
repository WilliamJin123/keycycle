# keycycle architecture

A Python library (PyPI `keycycle`) that rotates many LLM API keys as one, inside the caller's process. **Frozen since 2026-10-06:** wren's LLM gateway replaced it, and no repo imports it [frozen](decisions/2026-10-06-frozen-gateway-replaces.md).

- **Pool:** `RotatingKeyManager`, one per provider, counts each key in memory.
- **Wrap:** adapters give the `openai` or Agno interface with a key per call.
- **Limits:** YAML per provider, generated from the providers' own sources.
- **History:** optional SQL table `usage_logs`.

Each card in `decisions/` is one hard-to-change choice (an ADR). This page is the Q&A index; each answer links the current card.

<!-- sets: architecture-record-questions -->

## Runtime

- **AQ-1 Topology** A library in the caller's process; no server [pool](decisions/2026-01-08-in-process-key-pool.md). One wrapper holds one manager per provider [wrapper](decisions/2026-01-22-one-wrapper-many-providers.md).
- **AQ-2 Ownership and dependencies** Owns key choice, limits and retries. Depends on `openai` and Agno (optional extras) [adapters](decisions/2026-01-08-wrap-clients-no-monkeypatch.md) and SQLAlchemy [history](decisions/2026-09-08-usage-db-optional.md).
- **AQ-3 Invariants** A 429 never marks a key dead; 401, 402 and 403 always do [errors](decisions/2026-09-07-dead-key-on-401-402-403.md). Only the first `NUM_<PROVIDER>` keys load [keys](decisions/2026-09-07-num-caps-the-fleet.md).
- **AQ-4 Durable execution** N/A: each call is one request; the caller owns retries past the key pool.
- **AQ-5 Queues and claims** N/A: no queue. A caller with no free key waits up to 120 s ([how](how-it-works/key-selection.md)) [wait](decisions/2026-09-07-wait-for-rate-window.md).
- **AQ-6 Ordering and mutual exclusion** A lock inside the process guards the counters. Processes share nothing [pool](decisions/2026-01-08-in-process-key-pool.md).
- **AQ-7 Leases and dead-worker recovery** N/A: no workers. A dead key stays out until restart [errors](decisions/2026-09-07-dead-key-on-401-402-403.md).
- **AQ-8 Dead letters** N/A: a call that finds no live key raises to the caller, with the reason dead or rate-limited [wait](decisions/2026-09-07-wait-for-rate-window.md).
- **AQ-9 Idempotent retries** A failed call fails over to the next key; the request is the caller's, unchanged [adapters](decisions/2026-01-08-wrap-clients-no-monkeypatch.md).

## Data

- **AQ-10 Store of record** Memory for rotation; `usage_logs` (TiDB, MySQL or SQLite) for history, reloaded on start [history](decisions/2026-09-08-usage-db-optional.md).
- **AQ-11 Tenant isolation** N/A: one caller per process. Keys are split by provider [wrapper](decisions/2026-01-22-one-wrapper-many-providers.md).
- **AQ-12 Format changes** Model YAMLs are generated; edit the sync script, not the YAML [models](decisions/2026-10-01-model-yamls-generated.md).
- **AQ-20 Partitioning** By provider: keys split per provider [wrapper](decisions/2026-01-22-one-wrapper-many-providers.md). No stored data to split.

## Outside

- **AQ-13 Outside services** OpenAI-compatible endpoints of Gemini, OpenRouter, Groq, Cerebras, Cohere, Moonshot and Mistral [limits](decisions/2026-01-19-limits-per-model-or-global.md).
- **AQ-14 Caps** RPM, TPM, RPD and TPD per key and model, or one budget per key (OpenRouter); overrides per key or plan ([how](how-it-works/key-selection.md)) [limits](decisions/2026-01-19-limits-per-model-or-global.md).
- **AQ-15 Secrets** Keys from the caller's env file as `<PROVIDER>_API_KEY_<n>` [keys](decisions/2026-09-07-num-caps-the-fleet.md). The PyPI token from the env file [publish](decisions/2026-01-07-publish-to-pypi.md).
- **AQ-16 Human approval** N/A: no step waits on a person.

## Run and change

- **AQ-17 Release** `publish.sh` to PyPI [publish](decisions/2026-01-07-publish-to-pypi.md). The daily sync release is disabled [models](decisions/2026-10-01-model-yamls-generated.md). License PolyForm Strict [license](decisions/2026-09-27-polyform-strict.md).
- **AQ-18 Settings** Constructor and `from_env` arguments; `track_usage` per wrapper, manager or call [history](decisions/2026-09-08-usage-db-optional.md).
- **AQ-19 Observability** `print_global_stats`, `print_key_stats`, `print_model_stats` read the in-memory counters [history](decisions/2026-09-08-usage-db-optional.md).

## How it works

The mechanisms the cards name, explained step by step.

<!-- notes: made by record.mjs --write; do not edit -->

- [Key selection: sliding windows, token reservation, cooldown, dead keys, bounded wait](how-it-works/key-selection.md): Round-robin over keys. A key is used only if its sliding windows have room for the request's estimated tokens. A 429 cools the key; 401, 402 and 403 kill it; with no key free, the caller waits up to 120 s.

<!-- /notes -->

## Timeline

<!-- timeline: made by record.mjs --write; do not edit -->

Every choice as problem → card: [TIMELINE.md](TIMELINE.md).

### Data

- 2026-09-07 [`NUM_<PROVIDER>` caps the key set; keys past it stay parked](decisions/2026-09-07-num-caps-the-fleet.md) (current) → 2026-09-07 [Load every `<PROVIDER>_API_KEY_<n>` that exists; `NUM_` only warns](decisions/2026-09-07-scan-all-key-indexes.md)

### Runtime

- 2026-09-07 [Key cooldown: 429 cools 30 s; 401, 402, 403 mark dead](decisions/2026-09-07-dead-key-on-401-402-403.md) (current) → 2026-09-07 [A 402 marks the key dead for the process](decisions/2026-09-07-dead-key-on-402.md)

<!-- /timeline -->
