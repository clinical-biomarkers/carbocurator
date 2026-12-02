<a id="readme-top"></a>

<!--
*** This doc is created using the Best-README-Template style:
*** https://github.com/othneildrew/Best-README-Template/
-->

<!-- PROJECT SHIELDS -->

[![Pipeline][pipeline-shield]][pipeline-url]
[![Issues][issues-shield]][issues-url]

[![Ollama][ollama-shield]][ollama-url]
[![LangGraph][langgraph-shield]][langgraph-url]
[![Chroma][chroma-shield]][chroma-url]

<br>

<div align="center">
	<h1 align="center">Glycan Biomarker Curator Agent</h1>
	<p align="center">
		LLM-assisted pipeline for screening glycoscience literature and curating glycan-disease biomarker relations.
		<br />
		<a href="#getting-started"><strong>Quick Start >></strong></a>
		<br />
		<br />
		<a href="#usage">Usage</a>
		&middot;
		<a href="#data">Data</a>
	</p>
</div>

<div align="left">
	<div style="display: inline-block; text-align: left; border: 1px solid #888; border-radius: 30px; max-width: 340px;">
		<details style="padding: 10px 20px 0px;">
			<summary><strong>&nbsp&nbspTable of Contents</strong></summary>
			<ol>
				<li><a href="#about-this-project">About this project</a></li>
				<li><a href="#getting-started">Getting started</a></li>
				<li><a href="#usage">Usage</a></li>
				<li><a href="#data">Data source</a></li>
				<li><a href="#data-model">Data model</a></li>
			</ol>
		</details>
	</div>
</div>

## About This Project

This repository provides an end-to-end curation workflow for glycan biomarker literature. It reads PubMed abstract records, screens for biomarker relevance, performs glycan entity and relation extraction, maps entities to biomedical ontologies, validates extracted claims against evidence text, scores confidence, and exports structured JSONL curation outputs.

The workflow is implemented as a LangGraph state machine wired in `src/carbocurator/graph.py` (one module per node under `src/carbocurator/nodes/`) with node-level responsibilities for:

- abstract screening (`N01`)
- optional full-text retrieval from PMC (`N02`)
- glycan NER (`N03/N03a`)
- role-driven relation extraction (`N04/N04a`): identify biomarker role(s), then run
  role-specific describe + structure prompts/schemas per role
- deterministic ontology mapping (`N05`): exact/alias → semantic → bounded adjudication
- role-aware validation/refinement and deduplication (`N06`)
- batch JSONL export (`N08`)

Core capabilities include:

- Local Ollama inference for reasoning and extraction models.
- Hybrid ontology mapping using exact string lookup plus Chroma semantic retrieval.
- Resume-safe curation runs via `curated_list.jsonl` hash-based tracking.
- Structured, auditable outputs (curations, runlogs, violations, tool calls, model metadata).

<p align="right"><a href="#readme-top">back to top ^</a></p>

## Getting Started

### Prerequisites

- Linux or HPC environment with Python `3.12`
- Ollama installed locally
- (Recommended) `NCBI_EMAIL` (your contact email; NCBI asks for one) and `NCBI_API_KEY` (higher Entrez
  rate limits), in the environment or a git-ignored `.env`. Used by the pipeline and `scripts/fetch_abstracts.py`.

Install Ollama:

```sh
curl -fsSL https://ollama.com/install.sh | sh
```

Or use the official installer: https://ollama.com/download

### Installation

1. Enter this repository:

```sh
cd carbocurator
```

2. Pull required Ollama models.

This project uses:

- reasoning model: `gpt-oss:20b`
- embedding model: `mxbai-embed-large:335m` (ontology semantic search)

```sh
ollama pull gpt-oss:20b
ollama pull mxbai-embed-large:335m
ollama list
```

3. Create and activate a virtual environment in the repo (`.venv/`, git-ignored) with Python 3.12:

```sh
python3.12 -m venv .venv          # or, without a system 3.12: uv venv --seed --python 3.12 .venv
source .venv/bin/activate
```

4. Install the package and its dependencies at the pinned versions:

```sh
python -m pip install -e ".[test,scripts]" -c constraints.txt
```

`constraints.txt` pins every package to the version the golden recordings were made with. Without it pip
takes the newest releases allowed by `pyproject.toml`, and a different langchain-ollama changes the exact
request sent to Ollama, so the golden replay test fails even though the code is unchanged. Every command
below assumes the `.venv` is active (or call `.venv/bin/python` directly).

5. Configure runtime settings in `config.yaml`.

Important fields:

- `ollama_models`: model names
- `ollama_params`: generation parameters
- `paths.input_abstracts`: input JSONL filename under `data/raw/abstracts/`
- `paths.curation_output_dir`: output subdirectory under `data/processed/curation/`

As shipped, `config.yaml` runs the 8-article example (`abstracts_example.jsonl`) into
`data/processed/curation/example/`. For the full corpus set `input_abstracts` to `abstracts_full.jsonl`
(4787 articles) or one of its 1000-article batches, and give the run its own `curation_output_dir`.

### Run Modes

Local workstation run:

```sh
bash main_pc.sh
```

This script starts `ollama serve` and runs:

```sh
python -u -m carbocurator run          # curate config.yaml paths.input_abstracts
python -m carbocurator draw-graph      # optional: render doc/graph_diagram.png (needs network)
```

Slurm/HPC run:

```sh
sbatch main_slurm.sh
```

The Slurm script loads an Ollama module, starts the Ollama server, activates the repo's `.venv`, and
executes the same graph pipeline. Submit it from the repo root, and create the `.venv` on the cluster
(Setup steps 3-4): a virtual environment built on another machine does not move.

<p align="right"><a href="#readme-top">back to top ^</a></p>

## Usage

### Project Structure

```bash
.
|-- README.md
|-- config.yaml                        # Model + path configuration
|-- main_pc.sh                         # Local launcher
|-- main_slurm.sh                      # Slurm launcher
|-- requirements.txt
|-- data
|   |-- raw
|   |   `-- abstracts                  # PubMed abstract JSONL inputs
|   |       |-- abstracts_full.jsonl   # the 4787-article corpus (pmids.txt, translation.txt, pid_full.tsv: its provenance)
|   |       |-- abstracts_0001-1000.jsonl ... abstracts_4001-4787.jsonl   # the same corpus in 1000-article batches
|   |       |-- abstracts_example.jsonl  # 8-article example run by the default config.yaml
|   |       `-- archived/              # git-ignored: older corpora and test subsets
|   |-- processed
|   |   `-- curation                   # Batched curation outputs
|   `-- workspace                      # Ontology term files + Chroma stores
|       |-- bgsl_terms.txt             # glycan lexicon (built from a bGSL release TSV)
|       |-- bgsl_vectorstore/
|       |-- go_complex_terms.txt       # protein complexes (GO cellular_component)
|       |-- go_complex_vectorstore/
|       |-- disease_ontology_v2.txt
|       |-- doid_vectorstore/
|       |-- uberon_terms.txt
|       `-- uberon_vectorstore/
|-- logs                               # Slurm stdout/stderr
|-- scripts
|   |-- fetch_abstracts.py             # PubMed query + abstract ingestion
|   |-- prepare_corpus.py              # clean/validate an abstracts JSONL, add PMCIDs
|   |-- build_bgsl_terms.py            # bGSL release TSV -> bgsl_terms.txt
|   |-- build_go_complex_terms.py      # GO cellular_component -> go_complex_terms.txt
|   |-- build_biomarker_tsv.py         # flatten a run's curations into one TSV
|   |-- audit_curation_run.py          # adversarial audit (programmer/ontologist/biologist)
|   |-- inspect_curation_run.py        # sanity report for one run directory
|   `-- compare_curation_runs.py       # A/B two runs over the same input
|-- src/carbocurator
|   |-- cli.py                         # `python -m carbocurator run | draw-graph`; the corpus loop
|   |-- graph.py                       # the graph: every node and edge, in article order
|   |-- state.py                       # AgentState: every key with its writer and reader
|   |-- config.py / models.py          # config.yaml + paths / the chat clients per call type
|   |-- nodes/                         # one module per node (N01 screening ... N08 export)
|   |-- prompts/templates/*.prompt     # every prompt, versioned, with declared variables
|   |-- roles/roles.yaml               # biomarker roles: definitions, questions, fields
|   |-- schemas.py                     # input schema + grammar schemas (per-role structure)
|   |-- llm/                           # standalone model layer (ChatClient, usage, parsing)
|   |-- ontology/                      # deterministic resolvers + curated aliases
|   |-- text/                          # PMC fetch, sentence index, normalisation
|   `-- registry.py                    # curated_list.jsonl resume/skip
`-- tests
    |-- unit_tests/                    # pure-function tests, prompt/role/schema snapshots
    |-- golden/                        # offline replay of recorded model/API calls
    `-- fixtures/golden/               # fixture articles, cassettes, expected outputs
```

### LLM Workflow

The graph in `src/carbocurator/graph.py` runs the following workflow:

1. `N01_AbstractScreener`
   Decides `RELEVANT/IRRELEVANT`, study type, and whether full text is needed.

2. `N02_FullTextRetrieval` (conditional)
   If PMCID is available and full text is needed, fetches and parses PMC JATS XML.

3. `N03/N03a` Glycan NER
   Extracts glycan structure terms and sentence evidence from full text or abstract mode.
   Excludes umbrella terms and undecipherable peak labels (e.g., `GP20`, `IGP33`), and keeps the
   glycan term pure (no protein/tissue names; bare adjectives become `<adjective> glycan`).

4. `N04/N04a` Relation Extraction (role-driven)
   Three simple steps so each call stays within the small model's limits:

- role identification: which of the 7 BEST biomarker roles the article supports, and the glycans for each;
- per-role _describe_: the role definition plus its guided questions, which are written to
  cover that role's required fields;
- per-role _structure_: grammar-constrained JSON with that role's schema.
  Roles are a non-exclusive list, so a glycan playing several roles yields one relation with a role
  list and role-keyed annotations. Role specs live in `src/carbocurator/roles/roles.yaml`.

5. `N05_OntologyMapper` (deterministic)
   No LLM tool-calling loop. Each entity is resolved by exact/alias lookup, then semantic search
   (top-k = 8); only semantic-only hits go to a single bounded adjudication call. Type-aware routing:

- glycan → bGSL (exact term/exact-synonym match + semantic only; **no fuzzy match**)
- disease → DOID
- specimen → UBERON/CL (tissue/organ/fluid/circulating cell) or Cellosaurus (cell line)
- species → NCBI Taxonomy
- protein → curated alias → UniProt (single gene) → GO `cellular_component` complex branch

Every API-backed lookup (UniProt, Cellosaurus, NCBI Taxonomy) **verifies** its result: a record is
accepted only when the query IS one of that record's own labels, never merely a substring of one.
This is not optional polish — `protein_name:IgG` returns the IgG _receptor_ and
`protein_name:transferrin` the transferrin _receptor_, and taking the first hit unchecked made
~65% of protein ids wrong in an earlier run.
A match is never forced; entities with no true equivalent stay unmapped.

6. `N06_ValidateRefine`
   Role-aware validation: checks the evidence supports the assigned role and its required fields,
   applies fix/split/reject, and deduplicates relations. The validator is told when a relation is
   one component of a multi-marker panel, so a component is judged on panel membership rather than
   on whether it performs alone.

7. `N08_Exporter`
   Writes batched JSONL artifacts to `data/processed/curation/<run_name>/`.

### Updating the protein-complex lexicon

```sh
python scripts/build_go_complex_terms.py
```

Downloads `go-basic.obo` if needed and writes `data/workspace/go_complex_terms.txt` — the
`cellular_component` complex branch (~2000 terms), seeded from `protein-containing complex` and
expanded to the leaves. This replaced the EBI Complex Portal API, which took the first search hit
unchecked and was wrong on every assignment it made.

### Lookup keys are folded; exported values are not

Exact matching compares `normalize_lookup_key()` on BOTH sides — query and dictionary. It folds
hyphens to spaces, Greek letters to words, accents and subscripts away, and deletes invisible
characters. Measured against every term file, these folds introduce **zero** collisions, so the
comparison after folding is still exact equality — not fuzzy matching. Exported values keep their
original spelling. Alias tables are re-keyed through the same function at import, otherwise
hand-written entries like `covid-19` would never be reachable.

### Schema rule: carried fields are required but nullable

Every field the structure prompt asks for sits in the schema's `required` list with a nullable
type. This is load-bearing rather than stylistic: under grammar-constrained decoding the model
simply omits optional properties, so a field described only in prose comes back empty however
clearly the prompt asks for it. Measured on a description that named the assay, the sample prep
and the carrier protein outright, `measurement_method` and `sample_preparation` were null 100% of
the time as optional keys and filled correctly once moved into `required`. Nullable keeps the
model free to answer "not stated" instead of inventing a value.

### Input Preparation

To fetch abstracts from PubMed and generate a JSONL queue:

```sh
python scripts/fetch_abstracts.py
```

Outputs are written under `data/raw/abstracts/` (PMIDs, query translation, and abstracts JSONL).
Note that this overwrites `pmids.txt`, `translation.txt` and `abstracts.jsonl` there.

### Updating the bGSL glycan lexicon

The glycan resource is bGSL (Biomarker Glycan Structure Lexicon); the earlier name GSD is retired.
To adopt a new bGSL release, drop its text-mining TSV into `data/workspace/` and rebuild:

```sh
python scripts/build_bgsl_terms.py
```

This writes `data/workspace/bgsl_terms.txt`, one term per line with every field labelled by its
TSV header name (`term`, `bgsl_id`, `exact_synonyms`, `abbreviations`, `broad_synonyms`,
`narrow_synonyms`, `related_synonyms`, `description`). Rows flagged `hidden` in the release are
excluded together with their synonyms and abbreviations — they are hyper-specific forms that would
push the wording an author actually used out of a top-k retrieval.

The vector store rebuilds itself on the next run: each Chroma store keeps a `.source_sha256` stamp
of the term file it was built from, and a mismatch discards and reindexes it.

Glycan lookup is **exact term or exact synonym first, then semantic retrieval** (top-k = 8) with a
single bounded adjudication call. Abbreviations and broad/narrow/related synonyms are deliberately
NOT indexed for exact matching — they are not equivalents, so they must not assign an id on their
own — but they stay in the embedded document, so they still pull the right candidate into the
semantic tier. There is no fuzzy string matching anywhere in glycan resolution.

### Inspecting a run

```sh
python scripts/inspect_curation_run.py <run_name>
```

```sh
python scripts/compare_curation_runs.py <run_a> <run_b>
```

<p align="right"><a href="#readme-top">back to top ^</a></p>

## Data

### Data Source

| Resource                                                              | Role in Pipeline                                | Access Method                                                                  |
| --------------------------------------------------------------------- | ----------------------------------------------- | ------------------------------------------------------------------------------ |
| PubMed                                                                | Primary literature discovery + abstracts        | NCBI Entrez via `scripts/fetch_abstracts.py`                                   |
| PubMed Central (PMC)                                                  | Full-text retrieval for selected PMCID articles | Entrez `efetch(db="pmc")` in `utils.retrieve_pmc_fulltext`                     |
| bGSL (Biomarker Glycan Structure Lexicon; supersedes the retired GSD) | Glycan term mapping target                      | `data/workspace/bgsl_terms.txt` + Chroma in `data/workspace/bgsl_vectorstore/` |
| Disease Ontology (DOID)                                               | Disease normalization                           | Local text resource + Chroma                                                   |
| Uberon / CL                                                           | Specimen and anatomy normalization              | Local text resource + Chroma                                                   |
| Cellosaurus                                                           | Cell line normalization                         | REST API lookup (verified; several code spellings tried)                       |
| Gene Ontology (`cellular_component`)                                  | Protein-complex normalization                   | `data/workspace/go_complex_terms.txt` + Chroma                                 |
| NCBI Taxonomy                                                         | Species normalization                           | Entrez taxonomy queries                                                        |
| UniProt                                                               | Single-gene protein normalization               | UniProt REST (`reviewed:true`, label-verified)                                 |

### Output Data Artifacts

Each run writes batch files such as:

- `curated_list.jsonl` (resume and status tracking)
- batch files hold up to 500 articles each
- `curations_batch_001.jsonl` (primary curation payload)
- `runlog_batch_001.jsonl` (counts and run summary)
- `violations_batch_001.jsonl` (validation issues)
- `errors_batch_001.jsonl` (error messages)
- `reasonings_batch_001.jsonl` (model reasoning traces)
- `tool_calls_batch_001.jsonl` (tool invocation records)
- `metadata_batch_001.jsonl` (LLM metadata)

<p align="right"><a href="#readme-top">back to top ^</a></p>

## Data Model

### Input Record Schema (JSONL)

Each input line must satisfy `INPUT_SCHEMA` in `src/carbocurator/schemas.py` and includes fields such as:

- `processing_id`, `pmid`, `pmcid`
- `title`, `abstract`
- optional metadata: keywords, MeSH, chemicals, journal, article date

Example:

```json
{
  "processing_id": "PID:0000001",
  "pmid": "40662295",
  "pmcid": "12269659",
  "title": "Trispecific SEED antibodies engineered for neutrophil-mediated cell killing.",
  "abstract": "Immunoglobulin (Ig) A has attracted interest...",
  "keywords": ["ADCC", "EGFR"],
  "mesh_names": ["Humans", "Protein Engineering"]
}
```

### Core Export Object (`curations_batch_XXX.jsonl`)

Each exported line contains:

- article identity (`pid`, `pmid`, `pmcid`, `title`)
- screening decision and confidence
- entity list (glycan structure term candidates)
- relation list with mapped identifiers and evidence
- provenance (ingest hash, batch offsets)

Relation objects include:

- glycan fields: `glycan_name`, `glycan_mapped_name`, `glycan_id`
- disease fields: `disease_name`, `disease_mapped_name`, `disease_id`
- context: `specimen` (with `annotation` for a disease/state qualifier split off the anatomical
  term), `sample_preparation`, `measurement_method`, `species_name/species_id`,
  `protein_name/protein_id`
- role: `biomarker_role` (list), `role_annotations` (role-keyed required/optional fields),
  `is_multicomponent`
- extraction metadata: `direction`, `metrics`, `measurement_method`, `sample_preparation`
- evidence payload: sentence text/index/section

Example relation snippet:

```json
{
  "glycan_name": "core fucosylation",
  "glycan_mapped_name": "core fucosylated N-glycan",
  "glycan_id": "bGSL:...",
  "disease_name": "hepatocellular carcinoma",
  "disease_mapped_name": "hepatocellular carcinoma",
  "disease_id": "DOID:684",
  "specimen": {
    "original": "serum",
    "annotation": null,
    "mapped_name": "blood serum",
    "mapped_id": "UBERON:0001977",
    "category": "tissue",
    "ontology": "UBERON",
    "source": "extracted"
  },
  "sample_preparation": "IgG isolated from serum on protein G beads; N-glycans released with PNGase F",
  "measurement_method": ["UPLC-HILIC-FLD"],
  "biomarker_role": ["diagnostic", "monitoring"],
  "role_annotations": {
    "diagnostic": {
      "target_condition": "hepatocellular carcinoma",
      "diagnostic_task": "presence_absence",
      "comparison_group": "healthy controls"
    },
    "monitoring": {
      "repeated_measurement": "serial serum sampling",
      "monitored_entity": "tumor burden",
      "change_direction": "rising"
    }
  },
  "is_multicomponent": false,
  "direction": "increased",
  "metrics": [{ "name": "AUC", "value": 0.84, "raw": "AUC 0.84" }],
  "evidence_sentences": [
    { "sentence": "...", "section": "ABSTRACT", "sentence_index": 7 }
  ]
}
```

<p align="right"><a href="#readme-top">back to top ^</a></p>

<!-- MARKDOWN LINKS -->

[pipeline-shield]: https://img.shields.io/badge/pipeline-langgraph-teal?style=for-the-badge
[pipeline-url]: https://github.com/glygener
[issues-shield]: https://img.shields.io/badge/issues-open-mediumaquamarine?style=for-the-badge
[issues-url]: https://github.com/glygener
[ollama-shield]: https://img.shields.io/badge/ollama-local%20llm-008080?style=for-the-badge
[ollama-url]: https://ollama.com
[langgraph-shield]: https://img.shields.io/badge/langgraph-workflow-008080?style=for-the-badge
[langgraph-url]: https://www.langchain.com/langgraph
[chroma-shield]: https://img.shields.io/badge/chroma-vector%20store-008080?style=for-the-badge
[chroma-url]: https://www.trychroma.com

## Development

```sh
python -m pytest            # offline: unit tests, prompt/role/schema snapshots, golden replay
```

- **Editing prompts**: `src/carbocurator/prompts/templates/*.prompt` (see the README there). Editing
  role definitions/questions/fields: `src/carbocurator/roles/roles.yaml`. Both are covered by snapshot
  tests, so any text change is deliberate: regenerate with `python -m tests.snapshots.capture`.
- **Golden replay** (`tests/golden/`): fixture articles in `tests/fixtures/golden/` are run through the
  real graph with every model/API call replayed from a cassette, and all exported files are compared
  field by field. Recording real replies on a GPU machine is described in `REFACTOR_NOTES.md`.
  A cassette is tied to the client library versions it was recorded with (stored in its `libraries`
  block; both recordings need langchain-ollama 1.1.0, as pinned in `constraints.txt`). A replay miss
  prints any version difference. When upgrading a pinned library, re-record (`REFACTOR_NOTES.md`) and
  regenerate `constraints.txt` from `pip list --format=freeze` in the same commit.
- **Model layer**: `carbocurator.llm` imports nothing else from the package and can be reused alone.
- Refactor history and every deletion with its evidence: `REFACTOR_NOTES.md`.
