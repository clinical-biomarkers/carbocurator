"""Chat models built from config.yaml, bound to their grammar schemas once."""
from carbocurator.adapters.ollama import build_chat_ollama
from carbocurator.config import config_data
from carbocurator.schemas import (
    build_ner_schema, build_screening_schema, build_validation_schema,
    build_section_filter_schema, build_adjudication_schema,
)

# Models (built via adapter from config.yaml)
REASONING_MODEL = build_chat_ollama(config_data=config_data, model_key="reasoning_model", format=None)
MINI_MODEL = build_chat_ollama(config_data=config_data, model_key="mini_model", format=None)
NANO_MODEL = build_chat_ollama(config_data=config_data, model_key="nano_model", format=None)

# Grammar-constrain every fixed-structure call: gpt-oss:20b under repeat_penalty=1.4 mangles
# free-text JSON keys (dropping data), so we force the schema wherever the shape is fixed.
# re_model stays unbound because role-ID/structure bind their own per-role schemas per call, and
# the describe step is intentionally free-text prose.
screening_model = REASONING_MODEL.bind(format=build_screening_schema())
ner_model = REASONING_MODEL.bind(format=build_ner_schema())
re_model = REASONING_MODEL           # role-driven RE: role-ID, per-role describe, per-role structure
adjudicator_model = REASONING_MODEL.bind(format=build_adjudication_schema())  # N05, bounded single call
validator_model = REASONING_MODEL.bind(format=build_validation_schema())
mini_model = MINI_MODEL.bind(format="json")                        # summarizer: dynamic section keys
nano_model = NANO_MODEL.bind(format=build_section_filter_schema())
