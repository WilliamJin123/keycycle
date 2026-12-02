---
title: "Load every `<PROVIDER>_API_KEY_<n>` that exists; `NUM_` only warns"
status: replaced
date: 2026-09-07
area: Data
replaces: []
replaced_by: [2026-09-07-num-caps-the-fleet]
covers: [keycycle/keycycle/core/utils.py]
verified: 44ee953
sources: [git: 1a652e3]
---
## Problem

`NUM_GROQ=24` with keys numbered past a gap left 10 live keys unloaded.

## Options

Not recorded.

## Choice

Scan all index variables in any order; warn when the count differs from `NUM_<PROVIDER>`.

## When to switch

Not recorded.
