# Prompt store

Every prompt the pipeline sends is a file in `templates/`. Edit the text there; no Python change is
needed unless you add a new variable.

```
id: describe                       <- must equal the file name
version: 1                         <- bump when you change the text
node: N04 step 2 describe          <- where it is used
variables: [label, entities]       <- every ${name} used in the text, and nothing else
description: one line
---
The prompt text. ${label} is replaced by the value of `label`.
```

Rules
- Everything after the `---` line is sent to the model, except the file's last newline. A blank first
  line is part of the prompt (most prompts start with one).
- Placeholders are `${name}`; write `$$` for a literal dollar sign. JSON braces need no escaping.
- Files starting with `_` are shared fragments (e.g. `_specimen_rule`) inserted into other prompts.
- `python -m pytest tests/unit_tests/test_prompts.py` checks that every placeholder is declared and
  supplied; `tests/unit_tests/test_snapshots.py` fails on ANY text change (by design: the curation must
  stay reproducible). After an intended change, regenerate the snapshot with
  `python -m tests.snapshots.capture` and record the change in REFACTOR_NOTES.md / the changelog.

Role-specific text (definitions, guided questions, required/optional fields) lives in
`../roles/roles.yaml`, not here.
