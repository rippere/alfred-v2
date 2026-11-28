"""SEP-2640 skills shipped with the stdio servers.

The lint runs on every fastmcp version (the files are static and land in cloud
context). Serving them is fastmcp 4.x only; on 3.2.4 those tests skip and the
folders are inert.
"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path

import fastmcp
import pytest
import yaml

from alfred.mcp import compat, meta_server, server, server_http
from alfred.mcp.meta_server import META_SKILLS_ROOTS, build_meta_server
from alfred.mcp.server import SKILLS_DIR, VAULT_SKILLS_ROOTS, build_vault_server
from alfred.mcp.server_http import build_http_server
from alfred.mcp.tools import ToolDeps

needs_skills = pytest.mark.skipif(not compat.skills_available(), reason="fastmcp 4.x skills only")

ALL_SKILL_FILES = sorted(SKILLS_DIR.glob("*/*/SKILL.md"))


def _served_files(root: Path) -> list[Path]:
    """Every file under a skills root. SkillsDirectoryProvider serves supporting
    files (references/, scripts/, ...) next to SKILL.md, so all of them land in
    cloud context, not just SKILL.md."""
    return sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts)


ALL_SERVED_FILES = _served_files(SKILLS_DIR)

#: Text the servers send in the initialize result (it reaches every session).
INSTRUCTION_TEXTS = {
    "server.INSTRUCTIONS": server.INSTRUCTIONS,
    "server.SKILLS_HINT": server.SKILLS_HINT,
    "meta_server.INSTRUCTIONS": meta_server.INSTRUCTIONS,
    "meta_server.SKILLS_HINT": meta_server.SKILLS_HINT,
    "server_http.INSTRUCTIONS": server_http.INSTRUCTIONS,
}

#: Never in a served skill or an instruction string: employer and hidden-vault
#: identifiers (the meta server never names a hidden vault), and secrets.
#: Each entry pairs a pattern with a sample it must catch.
FORBIDDEN_SAMPLES = [
    (re.compile(r"vault-employment", re.I), "/mnt/external/obsidian-vault-employment/x.md"),
    (re.compile(r"\bemployment\b", re.I), "the employment vault"),
    (re.compile(r"betson", re.I), "BETSON floor plan"),
    (re.compile(r"data-employment", re.I), "./data-employment"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"), "sk-" + "a" * 20),           # API-key shape
    (re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]{16,}"), "Bearer " + "b" * 20),  # literal token
    (re.compile(r"\b[A-Fa-f0-9]{32,}\b"), "c" * 40),                      # long hex secret
    (re.compile(r"\b[A-Za-z0-9+/]{40,}={0,2}"), "Q" * 44),                # long base64 blob
]
FORBIDDEN = [pat for pat, _ in FORBIDDEN_SAMPLES]

#: The only vault configs a skill may tell an agent to point the CLI at.
ALLOWED_CLI_CONFIGS = {"config-neuroscience.yaml", "config-finance.yaml", "config-personal.yaml"}


def _frontmatter(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"{path} has no frontmatter"
    return yaml.safe_load(text.split("---\n", 2)[1])


def test_skill_files_exist_where_the_servers_look():
    names = {p.parent.name for p in ALL_SKILL_FILES}
    assert names == {"vault-playbook", "cross-vault-playbook", "inbox-drop"}
    for root in (*VAULT_SKILLS_ROOTS, *META_SKILLS_ROOTS):
        assert root.is_dir(), root


@pytest.mark.parametrize("path", ALL_SKILL_FILES, ids=lambda p: p.parent.name)
def test_folder_name_matches_frontmatter_and_spec(path):
    fm = _frontmatter(path)
    assert fm["name"] == path.parent.name
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", fm["name"])
    assert fm.get("description"), "description is required by the Agent Skills spec"


def _forbidden_hits(text: str) -> list[str]:
    return [pat.pattern for pat in FORBIDDEN if pat.search(text)]


@pytest.mark.parametrize("path", ALL_SERVED_FILES, ids=lambda p: str(p.relative_to(SKILLS_DIR)))
def test_skill_text_carries_no_forbidden_strings(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    assert not _forbidden_hits(text), f"{path.relative_to(SKILLS_DIR)}: {_forbidden_hits(text)}"


@pytest.mark.parametrize("name", sorted(INSTRUCTION_TEXTS))
def test_instruction_text_carries_no_forbidden_strings(name):
    assert not _forbidden_hits(INSTRUCTION_TEXTS[name]), name


def test_lint_catches_what_it_claims():
    """Guard the guard: each pattern fires on its synthetic sample."""
    for pat, sample in FORBIDDEN_SAMPLES:
        assert pat.search(sample), pat.pattern


def test_lint_reaches_supporting_files(tmp_path):
    """A file next to SKILL.md is served too, so the lint must see it."""
    skill = tmp_path / "some-skill"
    (skill / "references").mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: some-skill\ndescription: x\n---\nok\n")
    (skill / "references" / "extra.md").write_text("Betson notes live here\n")
    files = _served_files(tmp_path)
    assert skill / "references" / "extra.md" in files
    assert any(_forbidden_hits(p.read_text()) for p in files)


def _all_skill_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in ALL_SERVED_FILES)


def test_cli_advice_names_only_the_allowed_satellite_configs():
    """No ``config-<vault>`` placeholder: it invites a hidden vault's config."""
    text = _all_skill_text()
    named = set(re.findall(r"config-[^\s`'\"]+", text))
    assert named <= ALLOWED_CLI_CONFIGS, f"skills name other configs: {sorted(named - ALLOWED_CLI_CONFIGS)}"
    assert "<vault>" not in text


def test_cli_examples_carry_the_required_query_text():
    """``alfred query`` needs a positional TEXT; an example without it just errors."""
    text = _all_skill_text()
    for m in re.finditer(r"alfred query[^`]*", text):
        assert re.match(r'alfred query "[^"]+"', m.group(0)), m.group(0)


def test_both_playbooks_forbid_reaching_hidden_vaults_another_way():
    for name in ("vault-playbook", "cross-vault-playbook"):
        text = next(p for p in ALL_SKILL_FILES if p.parent.name == name).read_text().lower()
        assert "hidden" in text and "any other" in text, name


def test_inbox_drop_flags_the_old_dedup_routing_description_as_stale():
    """Older notes (memory) call alfred:source a dedup/routing key; nothing reads it."""
    text = next(p for p in ALL_SKILL_FILES if p.parent.name == "inbox-drop").read_text()
    assert "provenance only" in text
    assert "out of date" in text


def _stub_deps() -> ToolDeps:
    return ToolDeps(cfg=object(), state_store=object(), engine=object())


def _skills_and_tools(mcp, *, with_extension: bool):
    async def go():
        if with_extension:
            from fastmcp.skills.client import SkillsClientExtension

            client = fastmcp.Client(mcp, extensions=[SkillsClientExtension()])
        else:
            client = fastmcp.Client(mcp)
        async with client as c:
            skills = await c.list_skills() if with_extension else None
            tools = await c.list_tools()
            resources = await c.list_resources()
            text = None
            if with_extension and skills:
                text = await c.read_resource(f"skill://{skills[0].frontmatter.name}/SKILL.md")
            return skills, tools, resources, text

    return asyncio.run(go())


@needs_skills
def test_vault_server_serves_vault_and_common_skills():
    skills, tools, _, text = _skills_and_tools(build_vault_server(_stub_deps(), enable_tasks=False),
                                               with_extension=True)
    assert sorted(s.frontmatter.name for s in skills) == ["inbox-drop", "vault-playbook"]
    assert len(tools) == 7
    assert text, "SKILL.md resource was not readable"


@needs_skills
def test_meta_server_serves_cross_vault_and_common_skills():
    skills, tools, _, _ = _skills_and_tools(build_meta_server({}, [], []), with_extension=True)
    assert sorted(s.frontmatter.name for s in skills) == ["cross-vault-playbook", "inbox-drop"]
    assert len(tools) == 4


@needs_skills
def test_client_without_the_extension_still_lists_every_tool():
    _, tools, resources, _ = _skills_and_tools(
        build_vault_server(_stub_deps(), enable_tasks=False), with_extension=False
    )
    assert len(tools) == 7
    assert "skill://vault-playbook/SKILL.md" in {str(r.uri) for r in resources}


@needs_skills
def test_http_server_serves_no_skills():
    _, tools, resources, _ = _skills_and_tools(build_http_server(_stub_deps()), with_extension=False)
    assert len(tools) == 7
    assert not [r for r in resources if str(r.uri).startswith("skill://")]


@needs_skills
def test_malformed_skill_folder_fails_at_construction(tmp_path):
    """Why HTTP gets no skills: a bad SKILL.md raises at startup, not per request."""
    from fastmcp.skills.provider import SkillsDirectoryProvider

    bad = tmp_path / "Bad_Name"
    bad.mkdir()
    (bad / "SKILL.md").write_text("---\nname: other\ndescription: x\n---\nbody\n")
    with pytest.raises(ValueError):
        SkillsDirectoryProvider(tmp_path)
