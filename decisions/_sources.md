# Sources

keycycle has no `designs/`. Its choices live in the README, commit messages and wren's LLM gateway doc.

- README.md, git: 0427510 → [](2026-01-08-in-process-key-pool.md)
- git: 973663a, aec1d77 → [](2026-01-08-wrap-clients-no-monkeypatch.md)
- git: aec1d77 → [](2026-01-19-limits-per-model-or-global.md)
- git: ca4de4d → [](2026-01-22-one-wrapper-many-providers.md)
- git: 1a652e3 → [](2026-09-07-scan-all-key-indexes.md)
- git: 7189cff → [](2026-09-07-num-caps-the-fleet.md)
- git: b8c903e → [](2026-09-07-dead-key-on-402.md)
- git: 9629f1e → [](2026-09-07-dead-key-on-401-402-403.md) [](2026-09-07-wait-for-rate-window.md)
- git: 914fe33, 1661e68 → [](2026-09-08-usage-db-optional.md)
- git: 87702ab → [](2026-10-01-model-yamls-generated.md)
- git: 2f7680a → [](2026-09-27-polyform-strict.md)
- git: 84d4569, 732be2d → [](2026-01-07-publish-to-pypi.md)
- wren: designs/2026-10-06-llm-gateway.md → [](2026-10-06-frozen-gateway-replaces.md)
  - The gateway's own routing and limits: wren's record.
- git: 37a003d, 059bb19, 44ee953
  - No card: CI added, removed with no reason, added again with ruff. Tooling, easy to change.
- git: 3c08dad, 974d8ac, d53fe9c
  - No card: key pinning (`get_specific_key`), 429 detection, the Moonshot and Mistral providers. API additions, easy to change.
- git: 916978d, 1bff70c, d4cb9e3, c6f171b, 362e78b, f87e688
  - No card: model syncs and workflow fixes.
