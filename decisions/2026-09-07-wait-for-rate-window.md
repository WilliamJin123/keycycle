---
title: "Rate window wait: up to 120 s for a key with room"
status: current
date: 2026-09-07
area: Runtime
replaces: []
replaced_by: []
covers: [keycycle/keycycle/key_rotation/rotation_manager.py, keycycle/keycycle/config/constants.py]
verified: 44ee953
sources: [git: 9629f1e]
---
## Problem

One key at its per-minute cap surfaced as "No available keys" and aborted the caller's run.

## Options

Not recorded.

## Choice

`acquire_key` blocks (polling) with a timeout while every key is in a rate window or cooldown, up to `KEY_WAIT_MAX_SECONDS` (120 s). It returns None only when all keys are dead or the wait ends. The error says dead or rate-limited ([how](../how-it-works/key-selection.md)).

## When to switch

Not recorded.
