---
title: "`NUM_<PROVIDER>` caps the key set; keys past it stay parked"
status: current
date: 2026-09-07
area: Data
replaces: [2026-09-07-scan-all-key-indexes]
replaced_by: []
covers: [keycycle/keycycle/core/utils.py]
verified: 44ee953
sources: [git: 7189cff, README.md]
---
## Problem

Scan-all loaded keys parked on purpose: keys past a gap are dead or spare.

## Options

Not recorded.

## Choice

Keys come from the env file as `<PROVIDER>_API_KEY_<n>`. The loader takes the first `NUM_<PROVIDER>` indexes that exist, in sorted order. Gaps inside that range are allowed; a short count warns; parked indexes are logged.

## When to switch

Not recorded.
