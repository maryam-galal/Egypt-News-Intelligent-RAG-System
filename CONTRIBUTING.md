# Contributing

Thanks for considering a contribution. This project is a local,
Python-based RAG system; there is no hosted service.

## Ground rules

- Keep changes consistent with the existing structure: `src/` for
  modules, `tests/` for standard-library `unittest` tests, `scripts/`
  for runnable scripts, `docs/` for documentation.
- Never commit secrets. `.env` is git-ignored; `.env.example` is the
  template.
- Do not reset production data, run paid API calls without explicit
  approval, or use Whisper.
- Answers must remain evidence-grounded (Arabic), cite only supporting
  evidence, include source dates and YouTube timestamps, and disclose
  uncertainty.

## Testing

Run the offline suite with:

```powershell
$env:PYTHONIOENCODING='utf-8'; .\.venv\Scripts\python.exe -m unittest discover -s tests
```

Add or update tests for any behavior change. Database-backed tests need a
disposable test database; see [docs/SETUP.md](SETUP.md).

## Documentation

Update the relevant `docs/*.md` file when you change behavior, limits,
or the data model. Keep the docs accurate about what was verified live
versus offline.
