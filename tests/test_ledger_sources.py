"""Repo discovery and commit counting for the life ledger, on real throwaway repos."""
from __future__ import annotations

import subprocess

import pytest
from typer.testing import CliRunner

from alfred.ledger import cli as L_cli
from alfred.ledger import config as C
from alfred.ledger import sources as S

OWNER = "ben@riphere.com"
DAY = "2026-12-22"


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _commit(repo, email, msg="x"):
    _git(repo, "-c", f"user.email={email}", "-c", "user.name=t", "commit", "--allow-empty",
         "-m", msg, "--date", f"{DAY}T12:00:00")


def _repo(path, *emails):
    path.mkdir(parents=True)
    _git(path, "init", "-q")
    for i, e in enumerate(emails):
        _commit(path, e, f"{path.name}-{i}")
    return path


@pytest.fixture
def root(tmp_path, monkeypatch):
    r = tmp_path / "Projects"
    r.mkdir()
    monkeypatch.setattr(C, "GIT_REPOS", ())
    monkeypatch.setattr(C, "GIT_ROOTS", (r,))
    return r


def test_new_repo_is_counted_without_being_listed(root):
    _repo(root / "brand-new", OWNER, OWNER)
    assert S.all_git_counts()["brand-new"][DAY] == 2


def test_other_peoples_repos_and_commits_are_left_out(root):
    _repo(root / "someone-elses", "a@example.com")
    _repo(root / "shared", OWNER, "colleague@example.com", "noreply@anthropic.com")
    counts = S.all_git_counts()
    assert set(counts) == {"shared"}
    assert counts["shared"][DAY] == 2  # owner + his agent, not the colleague


def test_worktrees_and_second_clones_do_not_count_twice(root):
    a = _repo(root / "a", OWNER)
    _git(a, "worktree", "add", "-q", str(root / "a-wt"), "-b", "wt")
    subprocess.run(["git", "clone", "-q", str(a), str(root / "b")], check=True, capture_output=True)
    assert sum(c[DAY] for c in S.all_git_counts().values()) == 1


def test_stash_is_not_a_commit(root):
    a = _repo(root / "a", OWNER)
    (a / "f").write_text("1")
    _git(a, "add", "f")
    _git(a, "-c", f"user.email={OWNER}", "-c", "user.name=t", "stash")
    assert sum(S.all_git_counts()["a"].values()) == 1


def test_no_repos_is_an_error_not_a_quiet_day(root):
    with pytest.raises(RuntimeError):
        S.all_git_counts()
    assert CliRunner().invoke(L_cli.ledger_app, ["repos"]).exit_code == 1


@pytest.mark.parametrize("text", ["users: 11 real (excluding tests)", "there are 11 real users out of 14"])
def test_crm_users_reads_both_phrasings(tmp_path, monkeypatch, text):
    (tmp_path / "crm-pm-20261228-0700.md").write_text(text)
    monkeypatch.setattr(C, "BRIEF_DIRS", [tmp_path])
    assert S.crm_briefs_by_day()["2026-12-28"]["crm_users"] == 11
