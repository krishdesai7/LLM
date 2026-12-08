# Agent instructions

- Before finishing a code change, run the checks in [docs/development.md](docs/development.md#checks): `uv format`, `uv run ruff check`, `uv run pyrefly check`, `uv check`, `uv run pytest`. Ty's findings (via `uv check`) are advisory, not gating.
- The vendored browser libraries in `src/llm/gui/static/vendor/` are pinned by hash. To update one, follow that folder's README and update its table.
