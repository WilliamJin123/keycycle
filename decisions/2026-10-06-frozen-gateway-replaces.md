---
title: "Frozen: wren's LLM gateway took over key rotation"
status: current
date: 2026-10-06
area: Run
replaces: []
replaced_by: []
covers: [README.md]
verified: adfc0a8
sources: [wren: designs/2026-10-06-llm-gateway.md]
---
## Problem

Each Lambda call started fresh, so in-process key state was lost.

## Options

- A: keycycle in each process: state lost per Lambda call.
- B: one gateway with a shared counter: a Cloudflare Worker with a Durable Object. (picked)

## Choice

keycycle gets no new work; no repo imports it. wren's `apps/llm-gateway` counts keys in one Durable Object. The PyPI package stays published.

## When to switch

A caller that runs as one long process needs free-key rotation again.
