---
title: "A key pool inside the caller's process, not a proxy"
status: current
date: 2026-01-08
area: Runtime
replaces: []
replaced_by: []
covers: [keycycle/keycycle/key_rotation/rotation_manager.py]
verified: 44ee953
sources: [README.md, git: 0427510]
---
## Problem

One free-tier key hits its rate limit fast; a caller needs many keys used as one.

## Options

Not recorded.

## Choice

Library, not a service: `RotatingKeyManager` holds each key's counters in memory, behind a lock, in the caller's process. Thread-safe and async-safe. No network hop; no state shared between processes.

## When to switch

Callers run as many short processes (Lambda) that lose the state: use a shared gateway. This happened for wren on 2026-10-06.
