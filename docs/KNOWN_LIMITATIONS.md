# Known limitations

This page lists limitations that are known in this environment. It does
not claim that the system is production-ready.

## Not verified live

- **Cohere transcription** (the audio → text path) was not run: no explicit
  approval for paid calls and no reachable service in this environment.
  The code path exists (`src/cohere_audio_transcription.py`,
  `src/cohere_transcript_adapter` usage via `src/cohere_audio_transcription.py`)
  and is disabled unless `COHERE_API_KEY` is set and
  `COHERE_TRANSCRIPTION_ENABLED=true` (and
  `YOUTUBE_DISCOVERY_ALLOW_COHERE=true` for on-demand discovery).
- **Whisper is not used** for this project.
- **Airflow native DAG loading** was not available (Airflow not installed
  in this environment). The manual workflow is the supported path.
- **Docker engine** was not available; container files are provided but
  not exercised.
- **Local API server / browser** health verification was not run in this
  environment.

## Data limitations

- Current fuel price questions can be answered only when verified pump
  prices for both fuel types exist in the archive; the current replay
  found no such verified current pump-price evidence, so the fuel case
  correctly abstains.
- The current acceptance replay was produced against the local archive
  and local Ollama; it is a local replay, not a live-service validation.

## Environment notes

- This working copy has no `.git` metadata; history and tracked-file
  secret audits could not be performed.
- `.env` contains real credentials; it is git-ignored. Never commit
  secrets.
- Several scratch/output files at the repository root are temporary and
  are excluded by `.gitignore` where applicable.
