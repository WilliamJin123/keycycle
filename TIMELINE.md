# keycycle timeline

<!-- timeline: made by record.mjs --write; do not edit -->

Each choice as problem → card, oldest first, by area. Indented: a later card that replaces or extends the one above. The why and the options are in each card; the front page is [ARCHITECTURE.md](ARCHITECTURE.md).

## Data

- **2026-09-07** `NUM_GROQ=24` with keys numbered past a gap left 10 live keys unloaded.
  → [Load every `<PROVIDER>_API_KEY_<n>` that exists; `NUM_` only warns](decisions/2026-09-07-scan-all-key-indexes.md) (replaced)
  - **2026-09-07** replaces: Scan-all loaded keys parked on purpose: keys past a gap are dead or spare.
    → [`NUM_<PROVIDER>` caps the key set; keys past it stay parked](decisions/2026-09-07-num-caps-the-fleet.md)
- **2026-09-08** Counters reset on restart, but a caller with no database must still work.
  → [Usage history in SQL, optional; in-memory counters always on](decisions/2026-09-08-usage-db-optional.md)

## Outside

- **2026-01-19** Providers count limits differently, and paid keys have higher limits than free ones.
  → [Rate limits per key and model from YAML, two strategies, per-key overrides](decisions/2026-01-19-limits-per-model-or-global.md)
- **2026-10-01** Hand-kept model lists and limits went stale: Cerebras dropped five models.
  → [Model YAMLs generated from each provider's own source](decisions/2026-10-01-model-yamls-generated.md)

## Run

- **2026-01-07** Callers install it with pip.
  → [Published to PyPI by `publish.sh` with a token from the env file](decisions/2026-01-07-publish-to-pypi.md)
- **2026-09-27** The source is public on GitHub and PyPI.
  → [PolyForm Strict 1.0.0 license](decisions/2026-09-27-polyform-strict.md)
- **2026-10-06** Each Lambda call started fresh, so in-process key state was lost.
  → [Frozen: wren's LLM gateway took over key rotation](decisions/2026-10-06-frozen-gateway-replaces.md)

## Runtime

- **2026-01-08** One free-tier key hits its rate limit fast; a caller needs many keys used as one.
  → [A key pool inside the caller's process, not a proxy](decisions/2026-01-08-in-process-key-pool.md)
- **2026-01-08** Rotation must sit under the caller's normal `openai` or Agno calls without changing them.
  → [Adapters wrap the vendor client; no monkeypatching](decisions/2026-01-08-wrap-clients-no-monkeypatch.md)
- **2026-01-22** A caller that used three providers had to build three wrappers.
  → [One `MultiClientWrapper` serves many providers](decisions/2026-01-22-one-wrapper-many-providers.md)
- **2026-09-07** A Cerebras key out of free credits answered 402 and stopped the whole run.
  → [A 402 marks the key dead for the process](decisions/2026-09-07-dead-key-on-402.md) (replaced)
  - **2026-09-07** replaces: Gemini answers a denied project with 403; only 402 marked a key dead, so a revoked key kept failing.
    → [Key cooldown: 429 cools 30 s; 401, 402, 403 mark dead](decisions/2026-09-07-dead-key-on-401-402-403.md)
- **2026-09-07** One key at its per-minute cap surfaced as "No available keys" and aborted the caller's run.
  → [Rate window wait: up to 120 s for a key with room](decisions/2026-09-07-wait-for-rate-window.md)

<!-- /timeline -->
