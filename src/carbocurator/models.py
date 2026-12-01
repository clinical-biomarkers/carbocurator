"""Chat clients built from config.yaml, bound to their grammar schemas once."""
from carbocurator.config import config_data
from carbocurator.llm import ChatClient
from carbocurator.schemas import (
    build_ner_schema, build_screening_schema, build_validation_schema,
    build_section_filter_schema, build_adjudication_schema,
)

REASONING_MODEL = ChatClient.from_config(config_data, "reasoning_model")
MINI_MODEL = ChatClient.from_config(config_data, "mini_model")
NANO_MODEL = ChatClient.from_config(config_data, "nano_model")

# Grammar-constrain every fixed-structure call: gpt-oss:20b under repeat_penalty=1.4 mangles
# free-text JSON keys (dropping data), so we force the schema wherever the shape is fixed.
# re_model stays unbound because role-ID/structure bind their own per-role schemas per call, and
# the describe step is intentionally free-text prose.
screening_model = REASONING_MODEL.with_schema(build_screening_schema())
ner_model = REASONING_MODEL.with_schema(build_ner_schema())
re_model = REASONING_MODEL           # role-driven RE: role-ID, per-role describe, per-role structure
adjudicator_model = REASONING_MODEL.with_schema(build_adjudication_schema())  # N05, bounded single call
validator_model = REASONING_MODEL.with_schema(build_validation_schema())
mini_model = MINI_MODEL.with_schema("json")                        # summarizer: dynamic section keys
nano_model = NANO_MODEL.with_schema(build_section_filter_schema())
