# Refactor notes

Maintainability refactor of the curation pipeline. Rule: for the same article, prompts, grammar schemas,
model parameters, node order and every exported JSON file stay byte-identical. Baseline commit: `e0c4678`.

## How "nothing changed" is proven
- `tests/golden/` replays recorded calls and diffs every exported batch file field by field and byte by
  byte against `tests/fixtures/golden/<recording>/expected/`. External calls are patched at the library
  boundary (ChatOllama.invoke, requests.get, Bio.Entrez.efetch/esearch, Chroma), so the harness is the
  same before and after the refactor; only `tests/golden/driver.py` knows the package layout.
- The cassette key for an LLM call is the exact request ChatOllama would send (messages, model, think,
  format schema in its key order, options, extra kwargs). Any prompt/schema/parameter change is a miss,
  reported with a diff against the nearest recorded request.
- `tests/fixtures/golden/scripted/`: 7 fixture articles with hand-written replies (no GPU). They drive
  every branch (discard, journal override, empty abstract, full text, bodyless PMC record, no PMCID,
  role-ID fallback, batched structure + re-ask, synonym canonicalisation, dropped glycan, specimen
  backfill/merge, adjudication, cell line + UniProt lookups, validator keep/fix/split/reject, invalid
  JSON, truncation retry, describe reasoning fallback). They prove plumbing, not model quality.
- `tests/snapshots/{prompts,roles,schemas}.json`: captured from the baseline; `test_snapshots.py`
  requires byte-identical prompts (all 7 roles), role specs and schemas (key order included).

### Recording real replies (GPU machine)
```
git worktree add ../carbocurator-baseline e0c4678      # the baseline, pre-refactor code
cp -r tests ../carbocurator-baseline/                  # the harness is new; copy it in
cd ../carbocurator-baseline
python -m tests.golden.record --mode live --name live  # needs ollama serve + network
cp -r tests/fixtures/golden/live <main checkout>/tests/fixtures/golden/
cd <main checkout> && python -m pytest tests/golden -q # replays scripted AND live
```
`record` refuses to start if a vector store is missing or stale (the ontology module would otherwise
delete and rebuild it).

## Known, unchanged quirks (reported, not fixed: fixing them would change behaviour)
- Truncation retry: `invoke_and_parse` re-invokes with `model.bind(temperature=0.7)`. With the installed
  langchain-ollama 1.1.0 / ollama 0.6.2, `ChatOllama._chat_params` forwards bound kwargs as top-level
  arguments of `ollama.Client.chat`, which has no `temperature` parameter, so the retry raises TypeError
  and the original truncated reply is always kept. Confirmed locally; check the GPU box's versions.
- `extra: {}` under every `ollama_params` entry in config.yaml is not a ChatOllama field and is dropped.
- `tests/unit_tests/test_roles.py`: 2 tests fail on this Mac only because the local chromadb 1.0.20 cannot
  open the synced vector stores (Rust panic). Not a code issue.
- The pipeline imports `jsonschema`, which was missing from requirements.txt.

## Commit log
| commit | what moved / changed | why / evidence |
|---|---|---|
| 0 | Added golden harness, scripted fixtures + baseline outputs, prompt/role/schema snapshots, these notes | safety net before any change; no pipeline code touched |

## Deletions
| item | evidence |
|---|---|
