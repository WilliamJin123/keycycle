---
title: "Key selection: sliding windows, token reservation, cooldown, dead keys, bounded wait"
covers: [keycycle/keycycle/key_rotation/rotation_manager.py, keycycle/keycycle/config/dataclasses.py, keycycle/keycycle/adapters/openai_adapter.py]
verified: 44ee953
---
## In one line

Round-robin over keys. A key is used only if its sliding windows have room for the request's estimated tokens. A 429 cools the key; 401, 402 and 403 kill it; with no key free, the caller waits up to 120 s.

## The pattern

Sliding-window log: keep each request's timestamp and count the ones inside the window. Reservation: book the estimate before the call and settle the real count after, so parallel calls do not overbook. Cooldown and circuit-open: a transient error benches a resource for a while; a permanent error removes it. Reference: [AWS, backoff and jitter](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/).

## How it works here

1. **Buckets.** `UsageBucket` per key and model: deques of request times and (time, tokens) for the last minute, hour and day. `GLOBAL` providers (OpenRouter) also keep one bucket per key for all models.
2. **Pick.** `get_key()` takes the lock and walks the keys from the last one used. It skips a key that is dead or within 30 s of its last 429. It takes the first key where `check_limits()` passes: request counts under RPM, RPH and RPD, and window tokens + pending + estimate under TPM, TPH and TPD.
3. **Reserve.** The chosen key adds the estimate (default 1000 tokens) to `pending_tokens`.
4. **Call.** The adapter builds a fresh vendor client with that key and calls it.
5. **Settle.** On success, `commit()` removes the reservation and adds the real token count. The database row is written only if tracking is on.
6. **Errors.** In the adapter:
   - temporary 429 (upstream congestion): same key, backoff 1 → 2 → 4 s ±10 % jitter (cap 10 s), 3 tries;
   - hard 429: `trigger_cooldown()`, rotate, 0.5 s pause;
   - 401, 402 or 403: `mark_dead()`, rotate;
   - other errors: settle with 0 tokens, raise.
   Up to 6 keys per call (`max_retries` 5).
7. **Wait.** `acquire_key()` retries `get_key()` every 1 s while all live keys are full or cooling. It stops when all keys are dead or after 120 s. The error says which.
8. **Clean.** A daemon thread trims old deque entries every 55 s; `stop()` wakes it at once.

## Edge cases

- A hard 429 or a dead key rotates without `commit()`, so the reservation stays in `pending_tokens`. Each 429 leaves the estimate (default 1000 tokens) booked for good on that key and model. After enough 429s, the key fails the TPM check until restart. Not fixed: keycycle is frozen.
- Counters live in one process. Two processes with the same keys each think they have the full limit.
- A dead key stays dead until restart, even if it is paid up later.
- A call that ends in a 429 or a dead-key error is not counted in the windows; only the cooldown slows retries on that key.

## Used by

<!-- used-by: made by record.mjs --write; do not edit -->
- [Rate limits per key and model from YAML, two strategies, per-key overrides](../decisions/2026-01-19-limits-per-model-or-global.md)
- [429 cools a key for 30 s; 401, 402 and 403 mark it dead](../decisions/2026-09-07-dead-key-on-401-402-403.md)
- [Wait up to 120 s for a key with room instead of failing](../decisions/2026-09-07-wait-for-rate-window.md)
<!-- /used-by -->
