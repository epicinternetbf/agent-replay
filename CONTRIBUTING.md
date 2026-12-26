# Contributing

Thanks for helping. This project is deliberately small and strict:

## Ground rules
- Python 3.11+ standard library only in `src/`; zero runtime
  dependencies, zero paid APIs, local-first.
- Events are append-only. No update/delete paths, ever.
- Parameterized SQL only. No string interpolation into queries.
- Tests never touch `data/traces.db` (see `tests/conftest.py`).
- Never commit trace databases, bundles, `.env` files, or keys —
  `.gitignore` covers them; keep it that way.

## Workflow
```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python demo/demo_replay.py
```
All tests must pass. New behaviour needs a test; bug fixes need a
regression test that fails before the fix. Realistic, seeded-random
tests are preferred over only fixed cases.

## Pull requests
Keep changes focused, describe the problem and the fix, and note any
behaviour change or limitation honestly. Security-sensitive changes
(redaction, dashboard, bundles) should say how they were probed.
