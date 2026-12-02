---
title: "One `MultiClientWrapper` serves many providers"
status: current
date: 2026-01-22
area: Runtime
replaces: []
replaced_by: []
covers: [keycycle/keycycle/multi_client_wrapper.py, keycycle/keycycle/legacy_multi_provider_wrapper.py]
verified: 44ee953
sources: [README.md, git: ca4de4d]
---
## Problem

A caller that used three providers had to build three wrappers.

## Options

Not recorded.

## Choice

Facade: one wrapper owns one `RotatingKeyManager` per provider and hands out clients by provider and model. Settings such as `track_usage` propagate to every manager. The old one-provider wrapper stays as `legacy_multi_provider_wrapper.py`.

## When to switch

Not recorded.
