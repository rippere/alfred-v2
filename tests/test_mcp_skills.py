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

from alfred.mcp import compat
from alfred.mcp.meta_server import META_SKILLS_ROOTS, build_meta_server
from alfred.mcp.server import SKILLS_DIR, VAULT_SKILLS_ROOTS, build_vault_server
from alfred.mcp.server_http import build_http_server
from alfred.mcp.tools import ToolDeps

needs_skills = pytest.mark.skipif(not compat.skills_available(), reason="fastmcp 4.x skills only")

ALL_SKILL_FILES = sorted(SKILLS_DIR.glob("*/*/SKILL.md"))

#: Never in a served skill: employer/vault-content identifiers and secrets.
FORBIDDEN = [
    re.compile(r"/mnt/external/vault-employment", re.I),
    re.compile(r"betson", re.I),
    re.compile(r"data-employment", re.I),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),          # API-key shape
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]{16,}"),  # literal bearer token
    re.compile(r"\b[A-Fa-f0-9]{32,}\b"),             # long hex secret
    re.compile(r"\b[A-Za-z0-9+/]{40,}={0,2}"),       # long base64 blob
]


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


@pytest.mark.parametrize("path", ALL_SKILL_FILES, ids=lambda p: p.parent.name)
def test_skill_text_carries_no_forbidden_strings(path):
    text = path.read_text(encoding="utf-8")
    for pat in FORBIDDEN:
        assert not pat.search(text), f"{path.parent.name}: forbidden pattern {pat.pattern!r}"


def test_lint_catches_what_it_claims():
    """Guard the guard: each pattern fires on a synthetic sample."""
    samples = [
        "/mnt/external/vault-employment/x.md",
        "BETSON floor plan",
        "./data-employment",
        "sk-" + "a" * 20,
        "Bearer " + "b" * 20,
        "c" * 40,
        "Q" * 44,
    ]
    for pat, sample in zip(FORBIDDEN, samples):
        assert pat.search(sample), pat.pattern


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
