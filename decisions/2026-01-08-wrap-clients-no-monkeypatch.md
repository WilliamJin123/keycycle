---
title: "Adapters wrap the vendor client; no monkeypatching"
status: current
date: 2026-01-08
area: Runtime
replaces: []
replaced_by: []
covers: [keycycle/keycycle/adapters/openai_adapter.py, keycycle/keycycle/adapters/generic_adapter.py, keycycle/keycycle/key_rotation/rotating_mixin.py]
verified: 44ee953
sources: [README.md, git: 973663a, git: aec1d77]
---
## Problem

Rotation must sit under the caller's normal `openai` or Agno calls without changing them.

## Options

Not recorded.

## Choice

Proxy pattern: `get_openai_client()` returns an object with the `openai` interface that picks a key per call and retries on the next key. Agno models get a mixin. A generic adapter covers any class that takes an `api_key`. The first version monkeypatched the clients; 973663a removed that.

## When to switch

Not recorded.
