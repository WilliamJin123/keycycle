---
title: "Rate limits per key and model from YAML, two strategies, per-key overrides"
status: current
date: 2026-01-19
area: Outside
replaces: []
replaced_by: []
covers: [keycycle/keycycle/config/enums.py, keycycle/keycycle/config/loader.py, keycycle/keycycle/multi_client_wrapper.py]
verified: 44ee953
sources: [README.md, git: aec1d77]
---
## Problem

Providers count limits differently, and paid keys have higher limits than free ones.

## Options

Not recorded.

## Choice

Each provider has a YAML of RPM, TPM, RPD and TPD per model. `PER_MODEL` (Gemini, Groq, Cerebras) counts each model apart; `GLOBAL` (OpenRouter) counts one budget across models. `key_limits` overrides the limits per key or per plan ([how](../how-it-works/key-selection.md)).

## When to switch

Not recorded.
