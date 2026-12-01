"""Configuration: config.yaml, repository paths and the run's input/output locations."""
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = Path(__file__).parents[2]

# Load configuration from YAML
config_path = REPO_ROOT / "config.yaml"
with open(config_path, "r") as f:
    config_data = yaml.safe_load(f)

# Project paths
INFILE_NAME = config_data["paths"]["input_abstracts"]
LIST_NAME = "curated_list.jsonl"

input_path = REPO_ROOT / "data" / "raw" / "abstracts" / INFILE_NAME
curation_dir = REPO_ROOT / "data" / "processed" / "curation" / config_data["paths"]["curation_output_dir"]
curation_dir.mkdir(parents=True, exist_ok=True)

list_path = curation_dir / LIST_NAME
if not list_path.exists():
    list_path.touch()
