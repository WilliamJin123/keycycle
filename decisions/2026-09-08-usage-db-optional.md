---
title: "Usage history in SQL, optional; in-memory counters always on"
status: current
date: 2026-09-08
area: Data
replaces: []
replaced_by: []
covers: [keycycle/keycycle/usage/db_logic.py, keycycle/keycycle/usage/usage_logger.py]
verified: 44ee953
sources: [README.md, git: 914fe33, git: 1661e68]
---
## Problem

Counters reset on restart, but a caller with no database must still work.

## Options

Not recorded.

## Choice

With a database (SQLAlchemy; TiDB or MySQL, SQLite works): every call goes to `usage_logs` and each key's counters reload on start. `track_usage=False` on the wrapper, the manager or one call: no database is built or needed. Rotation uses the in-memory counters either way.

## When to switch

Not recorded.
