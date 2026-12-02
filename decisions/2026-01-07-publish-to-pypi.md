---
title: "Published to PyPI by `publish.sh` with a token from the env file"
status: current
date: 2026-01-07
area: Run
replaces: []
replaced_by: []
covers: [publish.sh, keycycle/pyproject.toml]
verified: 44ee953
sources: [README.md, git: 84d4569, git: 732be2d]
---
## Problem

Callers install it with pip.

## Options

Not recorded.

## Choice

`publish.sh` builds with `python -m build` and uploads with twine, `--skip-existing` makes the publish idempotent: a rerun after a partial upload does nothing. Optional extras: `openai`, `agno`, `all`.

## When to switch

Not recorded.
