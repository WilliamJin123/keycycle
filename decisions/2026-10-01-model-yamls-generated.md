---
title: "Model YAMLs generated from each provider's own source"
status: current
date: 2026-10-01
area: Outside
replaces: []
replaced_by: []
covers: [scripts/sync_models.py, scripts/gemini_limits.sh, .github/workflows/sync-models.yml]
verified: 44ee953
sources: [README.md, git: 87702ab, git: b8c903e]
---
## Problem

Hand-kept model lists and limits went stale: Cerebras dropped five models.

## Options

Not recorded.

## Choice

`sync_models.py` reads the Groq and Cerebras limit docs, OpenRouter's free model list and the Gemini models API. Gemini free limits are only in AI Studio behind a login: `gemini_limits.sh` reads them through autobrowse. The `sync-models` workflow ran daily and published a patch on change; it is disabled since 2026-10-04.

## When to switch

Not recorded.
