"""Prompt store: every template parses, declares exactly its placeholders, and renders strictly."""
import pytest

from carbocurator import prompts
from carbocurator.prompts import Prompt, PromptError, _parse
from carbocurator.roles import ROLE_LIST


@pytest.mark.parametrize("prompt_id", prompts.all_prompt_ids())
def test_every_template_declares_exactly_its_placeholders(prompt_id):
    p = prompts.load(prompt_id)
    assert p.placeholders() == set(p.variables)
    assert p.version >= 1 and p.node


def test_missing_value_fails():
    with pytest.raises(PromptError, match="missing"):
        prompts.render("structure", label="diagnostic")


def test_unexpected_value_fails():
    with pytest.raises(PromptError, match="unexpected"):
        prompts.render("screening", label="x")


def test_undeclared_placeholder_in_a_file_fails(tmp_path):
    f = tmp_path / "bad.prompt"
    f.write_text("id: bad\nversion: 1\nvariables: [a]\n---\nuses ${a} and ${b}\n")
    with pytest.raises(PromptError, match="not declared"):
        _parse(f)


def test_final_newline_is_not_part_of_the_prompt(tmp_path):
    f = tmp_path / "p.prompt"
    f.write_text("id: p\nversion: 1\nvariables: []\n---\n\nline\n\n")
    assert _parse(f).text == "\nline\n"


@pytest.mark.parametrize("role", ROLE_LIST)
def test_role_prompts_render_for_every_role(role):
    d = prompts.build_describe_prompt(role, ["sialyl Lewis x"])
    s = prompts.build_structure_prompt(role)
    assert "${" not in d and "${" not in s
    assert "sialyl Lewis x" in d


def test_prompt_is_a_frozen_record():
    assert isinstance(prompts.load("ner"), Prompt)
