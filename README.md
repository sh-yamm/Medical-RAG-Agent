# Medical-RAG-Agent: `v1` branch (first build, v1 prompt only)

This branch is a snapshot of the system **as first built** (commit `7891bd8`, "eval harness"), before anything was learned
from testing. It keeps only the naive **v1 system prompt** (`prompts/system_v1.md`); v1 is the only accepted prompt
version in the API, the CLI and the eval.

It exists to show the starting point of the v1 → v2 iteration. For the finished system, see the `main` branch.

## What is different from `main`

- **Prompt:** only the 7-line v1 prompt. `main` adds `system_v2.md`, with an exact JSON template, codes only from the
  lookup tool, MEAT defined element by element, the outpatient uncertain-diagnosis rule and status definitions.
- **Pipeline:** the first version. These fixes, found later by evaluating and reviewing, exist only on `main`:
  - handling replies cut off by the token limit
  - repairs with thinking switched off
  - punctuation-insensitive code lookup
  - re-running a failed thinking-off answer with thinking on
  - a tool-error catch-all
  - "only a supported condition keeps a code"
  - the visit-date gate
  - the locked query embedder
  - human review when a tool fails
- **Docs and results:** no README walkthrough, architecture note or eval results yet.

## Run it

```
pip install -r requirements.txt
copy .env.example .env          then set NVIDIA_API_KEY
python cli.py ingest
python cli.py ask "Is CHF supported for P-102?"
python cli.py eval              runs the 10 cases with the v1 prompt
pytest -q
```

With the v1 prompt on the final code, the eval scored 5–6 of 10 (see `main`: `prompts/CHANGELOG.md`).
