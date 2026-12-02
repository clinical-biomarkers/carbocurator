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
The harness drives both layouts (`tests/golden/driver.py`), so record on the untouched baseline and
replay on main. From the main checkout, with the `.venv` active (README, Setup), `ollama serve` running
and network access:
```
git worktree add ../carbocurator-baseline e0c4678
rm -rf ../carbocurator-baseline/tests && cp -R tests ../carbocurator-baseline/tests
for d in data/workspace/*_vectorstore; do ln -s "$PWD/$d" "../carbocurator-baseline/$d"; done
(cd ../carbocurator-baseline && python -m tests.golden.record --mode live --name live)
cp -R ../carbocurator-baseline/tests/fixtures/golden/live tests/fixtures/golden/
python -m pytest tests/golden -q                       # replays scripted AND live on main
git worktree remove --force ../carbocurator-baseline
```
Done today with `--mode scripted` (this procedure, minus the network): the baseline produced the same 49
request keys and outputs with zero differences from the committed `scripted` recording.
`live` recorded on 2026-12-02 with this procedure (baseline e0c4678, gpt-oss:20b via Ollama 0.40.19 on an
Apple M4 Pro, conda env `gly_env`, real NCBI calls): 61 calls (42 LLM, 2 Entrez, 17 semantic), all 7
articles exported, 5 relations. Replayed on main (commit 25): every request key hit, every recorded call
used, zero output differences.
`record` refuses to start if a vector store is missing or stale (the ontology module would otherwise
delete and rebuild it).

## Known, unchanged quirks (reported, not fixed: fixing them would change behaviour)
- Truncation retry: `invoke_and_parse` re-invokes with `model.bind(temperature=0.7)`. With the installed
  langchain-ollama 1.1.0 / ollama 0.6.2, `ChatOllama._chat_params` forwards bound kwargs as top-level
  arguments of `ollama.Client.chat`, which has no `temperature` parameter, so the retry raises TypeError
  and the original truncated reply is always kept. Confirmed locally (ollama 0.6.1: `temperature` is not
  in `inspect.signature(ollama.Client.chat)`); check the GPU box's versions.
- `extra: {}` under every `ollama_params` entry in config.yaml is not a ChatOllama field and is dropped.
- The pipeline imports `jsonschema`, which was missing from requirements.txt.
- N03 vs N03a entity defaults differ (None vs "whole_structure"/"other"/"") and only N03 strips whitespace
  before deduplicating; now explicit in `nodes/ner.py` (`_FULLTEXT_DEFAULTS` / `_ABSTRACT_DEFAULTS`). Intended?
- `tags.lexicon_hits` (N01) is written but never read or exported.
- The scripted cassette is tied to the client library versions it was recorded with (now stored under
  `libraries` in cassette.json): langchain-ollama 1.1.0 / langchain-core 1.3.0 / ollama 0.6.1 /
  langgraph 1.0.7, all pinned in `constraints.txt` (commit 26; the project now uses a repo `.venv`
  instead of the conda env `gly_env` it was first verified in). Under anaconda base (langchain-ollama
  1.0.1) every LLM request misses because 1.0.1 does not send `logprobs`/`top_logprobs`; the miss report
  prints the version difference. Record and replay in the same environment.

## Commit log
| commit | what moved / changed | why / evidence |
|---|---|---|
| 0 | Added golden harness, scripted fixtures + baseline outputs, prompt/role/schema snapshots, these notes | safety net before any change; no pipeline code touched |
| 1 | Deleted unused functions, stubs and imports (see Deletions, rows marked 1) | 0 callers each; golden + snapshots unchanged |
| 2 | Deleted unreachable branches and unused state types/keys (rows marked 2) | golden + snapshots unchanged |
| 3 | Deleted approved scripts and LangGraph-template tests (rows marked 3) | nothing references them |
| 4 | One Entrez configuration (utils): email from $NCBI_EMAIL (default glycan.curator@example.com), key from $NCBI_API_KEY; ontology no longer re-sets the global | approved; only the contact email NCBI sees for PMC fetches changes (was the placeholder you@example.com until the first taxonomy lookup). Golden unchanged |
| 5 | scripts/fetch_abstracts.py: repo root is `parents[1]`, not `parents[2]` | approved script bug fix: it wrote to <parent of repo>/data/raw/abstracts/. Pipeline untouched |
| 6 | Moved src/agent → src/carbocurator (installable package, pyproject.toml); bare imports → `carbocurator.*`; run command `python -u -m carbocurator.graph` in main_pc.sh / main_slurm.sh (PYTHONPATH=src, or pip install -e .); tests/conftest.py puts src/ on sys.path; scripts import the package; jsonschema added to requirements | pure move + import rewrites; golden + snapshots unchanged |
| 7 | Split graph.py (1660 lines) into config.py (config.yaml + paths), models.py (ChatOllama clients + schema bindings) and nodes/{screening,retrieval,ner,relations,mapping,validation,export}.py; graph.py keeps routers, wiring and the run loop | pure move (line-level check: only import lines and the 3 `parents[2]` paths, now `REPO_ROOT`, differ); golden + snapshots unchanged |
| 8 | Split utils.py (1100 lines) by concern: registry.py (curated list, input validation), console.py (`_print_msg`), text/normalize.py, text/corpus.py (sentence index + model text), text/pmc.py (PMC fetch, the Entrez config, now with its own `load_dotenv()` so env is read regardless of import order), nodes/_call.py (`invoke_and_parse`), feature_scorer → nodes/screening, `_dedup_relations` → nodes/validation, `_relations_found` → graph, `build_agent_state_from_input_obj` → state.py. states.py → state.py; ontology.py → ontology/__init__.py + ontology/aliases.py (workspace path now `resolve().parents[3]`) | pure move (line-level check: only import lines and section banners differ); golden + snapshots unchanged |
| 9 | No import-time side effects: the `__main__` loop moved verbatim to cli.run_corpus (`python -m carbocurator run`), which creates the run dir; graph.py is now the readable wiring (`build_graph(curation_dir)`, routers, an article-path map in its docstring); N08 takes the run dir as an argument instead of a module global; the diagram is rendered only by `python -m carbocurator draw-graph`; config.py no longer mkdirs/touches; golden driver now runs the production loop (cli.run_corpus) | approved side-effect change (no PNG rewrite / network call / output-dir creation on import); golden + snapshots unchanged |
| 10 | New standalone package carbocurator/llm (imports nothing else from carbocurator; enforced by test_llm_layer.py): providers.py (ChatOllama kwargs merge moved verbatim, provider registry via optional `llm.provider`), client.py (`ChatClient.with_schema` = the old `.bind(format=...)`; `invoke` = old `_invoke_once` + truncation retry, same console lines), metadata.py (one InvocationMetadata + its log line), parse.py (`extract_json`), usage.py (token/cost meter; cli prints one 'LLM usage' line at the end of a run). Error retries (`llm.max_retries`, via Runnable.with_retry) and client timeout (`llm.timeout_seconds`) exist but default off. nodes/_call.py keeps only the pipeline-specific message texts/parsing; models.py builds ChatClients. adapters/ removed | identical requests: golden cassette keys (exact Ollama request) all hit; snapshots unchanged |
| 11 | Prompt store: prompts.py → prompts/templates/*.prompt (9 prompts + 2 shared fragments, header with id/version/node/variables, `${var}` placeholders) and one loader prompts/__init__.py (`load`, `render`, strict variable checking); the 7 static constants and the 2 role builders keep their names; prompts/README.md for editors; tests/unit_tests/test_prompts.py | text extracted programmatically from the old module; snapshot test proves every rendered prompt (7 static + describe/structure × 7 roles) byte-identical; golden unchanged |
| 12 | Roles as data: roles.py → roles/roles.yaml (order, aliases, per-role label/definition/must_prove/guided_questions/required_fields/optional_fields, commented for editors) + roles/__init__.py loader (same names: ROLE_LIST, ROLE_ALIASES, ROLE_SPECS, canonical_role, get_role_spec, role_required_keys; fields still (key, description) tuples) | YAML generated from the old dicts and round-trip checked; snapshot test proves ROLE_SPECS/LIST/ALIASES and every derived prompt and schema unchanged; golden unchanged |
| 13 | Logic-neutral dedup: (a) N03 and N03a entity building → one `_entities_from_ner` (nodes/ner.py) with the two paths' different defaults and dedup keys passed explicitly; (b) evidence-sentence lookup written twice (N06, N08) → `text.corpus.index_by_global` + `find_evidence_entry` | golden unchanged. Found while merging (kept, not fixed): N03a defaults alignment/aglycon to "whole_structure"/"other" and term to "" while N03 defaults them to None, and only N03 strips whitespace before case-insensitive dedup |
| 14 | Comments and docs only: every AgentState key documented with reducer / writer / reader; stale comments fixed (ontology header still said Complex Portal; aliases docstring pointed at a non-existent tools.py; N06 docstring and 'ready for scoring' described steps that do not exist; 'chunked' mode note); debris comments removed ('A little messy', 'little sloppy here', '###', 'Provided signature by user', 'Edges per plan') | golden + snapshots unchanged |
| 15 | Unit tests for pure parts (tests/unit_tests/test_pure.py): routers, documented node set, pinned initial state (flags key order), dict reducer, extract_json, index_corpus offsets, assembled model text, evidence lookup, run registry skip/process, input schema | tests only |
| 16 | README: new run commands, package layout, embedding model name (code uses mxbai-embed-large:335m, README said bge-large), removed the retired `negated_or_hedged` field and the missing `biomarker.md` reference, Development section; doc/per_role_design.md: N07 → N08, historical file names flagged | docs only |
| 17 | Golden driver clears the ontology module caches before and after a replay, so cached fake vector stores cannot leak into other tests (they had been making 2 environment-dependent unit tests pass spuriously) | tests only |
| 18 | Golden driver also runs the baseline (src/agent) layout, so recordings are made on e0c4678 and replayed on main; recording steps updated | verified: scripted re-record on a baseline worktree = same 49 request keys, zero output diffs |
| 19 | Cassettes store the client library versions (`libraries`); a replay miss prints recorded vs installed versions; driver puts src/ on sys.path so `python -m tests.golden.record` also works on main; scripted cassette stamped with its versions | tests only. Stamp evidence: scripted re-record on main in gly_env = identical 49 entries (order included) and byte-identical expected outputs; the only cassette diff is the added `libraries` block |
| 20 | Removed a redundant `nonlocal s_counter` in `text.corpus.index_corpus` (see Deletions) | golden + unit tests unchanged (107 passed) |
| 21 | README Development section: cassettes are tied to the recorded client library versions | docs only |
| 22 | Report scripts (audit/inspect/compare_curation_runs, build_biomarker_tsv) read batch files through one helper, scripts/_runfiles.batch_files, which keeps only `<stem>_batch_<digits>.jsonl` (what N08 writes) and warns on stderr about look-alikes it skips | approved. The 4787 per-role run folder holds 77 iCloud conflict copies (`... 2.jsonl`); 63 differ from their original (curations_batch_040: same 100 articles, 2 with different screening/results), so they are a second version, not duplicates, and were double-counted (4887 articles, 100 'duplicate' FAILs). After: 4787 articles, 0 duplicates. On a clean run (gpt-oss-20b-bgsl-v3-full-4787) all four outputs are identical before/after. Pipeline untouched; the copies themselves are left in place |
| 23 | scripts/audit_curation_run.py: the check its docstring promises ("no field asked for that the export drops") now runs. `SCHEMA_FIELD_EXPORTED_AS` maps each structure-schema field to where N07/N08 put it (e.g. change -> direction, specimen_annotation -> specimen.annotation); the audit fails on a schema field (any role, via the previously unused `ROLE_LIST`) with no mapping, and counts relations missing a mapped field | approved. Before: `schema_props` was computed and never used (pyflakes). Verified: golden expected output passes; a copy with sample_preparation and specimen.annotation removed fails with exactly those two; on the 4787 per-role run (older code) it reports measurement_method/sample_preparation/specimen.annotation absent from all 1256 relations, consistent with the existing required-key check; every other audit line unchanged on both real runs |
| 24 | registry.py: `datetime.utcnow()` (deprecated, 18 test warnings) -> `datetime.now(timezone.utc).replace(tzinfo=None)` at its 2 call sites | approved. Same naive ISO string (no `+00:00`), so curated_list.jsonl timestamps keep their format: checked on a fixed instant (identical strings) and on live calls (both naive). The golden test normalises these timestamps, so it cannot prove this by itself. 109 passed, 0 warnings |
| 25 | Added tests/fixtures/golden/live: real gpt-oss:20b replies recorded on the baseline (e0c4678) | tests only. `pytest tests/golden -v`: live PASSED, scripted PASSED (all 61 live request keys hit, none unused, outputs identical field by field and byte by byte); full suite 110 passed |
| 26 | Environment: repo `.venv` (Python 3.12) replaces the conda env; constraints.txt pins all 107 packages to the versions the golden recordings were made with (taken from gly_env); README Setup and Development updated; main_pc.sh activates `.venv` (main_slurm.sh left as is: the cluster needs its own .venv) | approved. A fresh venv built only from README steps + constraints.txt reproduces the package set exactly and passes the suite (110 passed, both golden replays) |
| 27 | scripts/fetch_abstracts.py parses its (empty) argument list before any NCBI call and gains a docstring stating what it overwrites | approved. Before: no argument parsing, so `--help` started a full PubMed fetch and overwrote data/raw/abstracts/{translation.txt,pmids.txt} and created abstracts.jsonl (happened once during the .venv smoke test; reverted from git, the new file removed). Verified with Entrez esearch/efetch/elink patched to fail: `--help` exits 0, a stray argument exits 2, a plain run still reaches NCBI first; data/raw/abstracts unchanged. Not changed: the script still sets `Entrez.email` to the placeholder your.email@here.com rather than $NCBI_EMAIL (commit 4 covered the pipeline only) |
| 28 | scripts/fetch_abstracts.py uses the pipeline's Entrez configuration (imports carbocurator.text.pmc: `.env`, NCBI_EMAIL default glycan.curator@example.com, NCBI_API_KEY) instead of its own; README prerequisites name NCBI_EMAIL | approved. Removed: placeholder `Entrez.email = "your.email@here.com"`, unused `NCBI_API_KEY = "YOUR_API_KEY"` constant, no-op `Entrez.email = Entrez.email`, now-unused `import os`. Verified with Entrez calls blocked and recorded: env unset -> email glycan.curator@example.com, key None; env set -> the given email/key; `--help` still exits 0; data/raw/abstracts unchanged. Changes only what the script tells NCBI, not what it fetches or writes |
| 29 | ontology `_entrez` docstring: the Entrez configuration lives in carbocurator.text.pmc, not the removed utils.py | comment only |
| 30 | README formatting (your edits: Quick Start link, list indentation, aligned tables, 2-space JSON) committed on their own | docs only |
| 31 | main_slurm.sh activates the repo `.venv`; README Slurm paragraph says to create it on the cluster and submit from the repo root | approved; `bash -n main_slurm.sh` ok. Pipeline untouched |
| 32 | data/raw/abstracts tidied: kept abstracts_full.jsonl (4787), its five 1000-article batches, pmids.txt/translation.txt/pid_full.tsv (its provenance); abstracts_verify8.jsonl renamed abstracts_example.jsonl; everything else moved to the git-ignored archived/ (your .gitignore line): abstracts_30121*, glycan_biomarker/, batchtest, bgsl_test, bgsl_test2, debug, eval_set, validate. config.yaml now runs the example into data/processed/curation/example/; README documents the folder and how to switch to the full set | approved. Evidence: no test, script or src file names any of the archived files (only prepare_corpus.py's docstring example names abstracts_30121*); the five batches concatenate byte-identically into abstracts_full.jsonl; the example is byte-identical to verify8, all 8 records pass INPUT_SCHEMA. The archived files leave git tracking but stay on disk; earlier commits still hold them |
| 33 | Exporter renumbered N08 -> N07 (legacy gap: an older N07 node was removed): graph node `N07_Exporter`, `node_n07_exporter`, its console lines (`Running N07`, `[N07] Exported`), every docstring/comment, the node-set unit test, README, doc/per_role_design.md. Also fixed the audit comment that called the mapping node N07 (it is N05). Rows above keep the N08 name they had at the time | approved. No exported file, cassette or snapshot contains the exporter's id (grep), so outputs cannot change: golden live + scripted PASSED, 110 passed. Not done: doc/graph_diagram.png still shows N08 (and the RETRY loop removed in commit 2) |
| 34 | doc/graph_diagram.png regenerated with `python -m carbocurator draw-graph` (mermaid.ink): shows N07_Exporter and no longer the N06 RETRY loop removed in commit 2 | approved; image checked by eye: 9 nodes N01..N07 incl. N03a/N04a, edges match build_graph |

## Deletions
| commit | item | evidence |
|---|---|---|
| 1 | `utils.resolve_evidence_locators` | imported by graph.py, never called; a second, diverged copy of the locator loop inlined in `_postprocess_relations` (different locator keys) |
| 1 | `utils.build_sections_dict` | imported by graph.py, never called; same grouping is done inside `assemble_summarized_fulltext_for_ner` |
| 1 | `utils.schema_validator` | TODO stub returning `[]`; only mentioned in a docstring |
| 1 | `utils.normalize_measurement_methods` | TODO identity stub (`return list(names)`); its one call site now does `list(...)` directly (approved) |
| 1 | `invoke_and_parse(messages=...)` | no caller passed it |
| 1 | `adapters.ollama`: `OllamaThinking`, `OllamaJSONResponse`, `_parse_response`, `invoke_json`, `chat_json` | 0 callers; duplicated the metadata extraction used in utils; `_parse_response` replaced every real reasoning string with "<empty>" (approved) |
| 1 | `adapters.ollama`: `_META_KEYS`, `_STRIP_FORMAT_LOGGED`, MLX `structured_output` strip | config.yaml never sets `structured_output`, so the branch never ran (approved) |
| 1 | `adapters.chroma`: `build_chroma_from_documents`, `load_chroma_documents` | 0 callers in src/ and scripts/ |
| 1 | `ontology.search_complex` | retired stub, 0 callers (approved) |
| 1 | `roles.role_optional_keys`, `roles.role_annotation_keys` | 0 callers |
| 1 | commented-out `__main__` example at the end of utils.py | dead string literal |
| 1 | unused imports (graph `Sequence`, `build_sections_dict`, `resolve_evidence_locators`; ontology `json`; prompts `ROLE_SPECS`; states `field`, `Tuple`, `BaseMessage`, `HumanMessage`; local `start_char` in `count_chars_per_section`) | pyflakes |
| 1 | `f` prefix on 3 strings without placeholders (graph.py) | pyflakes; text unchanged |
| 2 | N06 RETRY edge, `cond_after_validate`, `schema_status`, `loop_step` | `schema_status` was hard-coded "valid" and is not an AgentState key, so RETRY could never fire; `loop_step` was read only by that router. N06 now has a plain edge to N08 |
| 2 | N03 `isinstance(filt_json, list)` and NER list-wrapping "Patch"; N06 `isinstance(validation_json, dict)` raise; `isinstance(sum_json, dict)` guard | `_extract_json` raises unless the top level is a dict and `invoke_and_parse` returns `{}` otherwise, so the parsed output is always a dict |
| 2 | N06 `except json.JSONDecodeError` clause | nothing inside the try parses JSON; the broad `except Exception` (still reachable) is kept |
| 2 | N03a entity `"spans": []  # DEV` | never read or exported (N08 exports named entity keys only) |
| 2 | N02 second `flags["fulltext_license"] = ...` | same value already written two statements earlier |
| 2 | states: `Section`, `Corpus`, `Span`, `ValidatedRelation`, `CleanedRelation`, `EvidenceRecord`, `ScoredRelation`, `StrengthLabel`, `Outputs`; state keys `evidence`, `scored`, `loop_step`, `candidates.red_flags`, `provenance.source_line_no` | referenced only inside states.py; never written by a node nor exported. `flags` defaults (incl. `discard`) kept: flags is exported verbatim |
| 3 | scripts/04_utils/fetch_full.py | older copy of `utils.retrieve_pmc_fulltext` that has diverged (flat vs nested sections); no caller; hard-coded PMCID |
| 3 | scripts/04_utils/fetch_supp.py | debug script: runs at import on a hard-coded PMID, ends in `print(rec); quit()`; tests `isinstance(h.read, bytes)` (the method, not its result) |
| 3 | scripts/04_utils/fetch_xml.py | 8-line efetch demo on a hard-coded PMID; same call exists in fetch_abstracts.py |
| 3 | scripts/reprocess_empty.py | one-off repair: hard-codes abstracts_full.jsonl and 100 articles/batch (pipeline: 500); selects by processing_id, which collides across corpora, so on the current 26950 run it would reprocess the wrong articles and delete rows (approved) |
| 3 | scripts/repair_ontology_ids.py | one-off re-canonicalisation of runs finished before `ontology.canonicalize` existed (approved) |
| 3 | tests/conftest.py, tests/integration_tests/, tests/unit_tests/test_configuration.py | LangGraph template placeholders; import `agent.graph` which cannot resolve (no package), `graph` is an uncompiled StateGraph; recorded as failed in .pytest_cache |
| 3 | tests/unit_tests/test_graph.py, tests/unit_tests/template.sh | toy add/multiply agent on qwen3:8b with no test functions; writes graph.png at import |
| 10 | src/carbocurator/adapters/ (package) | merged into llm/; re-export `__init__` had no importers left |
| 10 | langchain_community fallback imports in adapters/chroma.py | langchain-ollama is a hard dependency (ChatOllama is imported unconditionally), so the fallback could only mask a broken install |
| 14 | commented-out `###"abstract": ...` line in N08's curation record | dead comment |
| 14 | `final_state = None`, `#print(s)` and the stream-mode comment in the run loop | unused local (pyflakes) / commented-out code |
| 20 | `nonlocal s_counter` in `build_section_locators` (text/corpus.py) | pyflakes: never assigned in that scope; the inner `emit_paragraph`, which does assign it, declares its own `nonlocal`, which resolves to `index_corpus`'s binding either way |
