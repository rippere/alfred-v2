"""scripts/alfred-watchdog.sh: restart, then alert once per incident.

Runs a copy of the script whose INBOX and WORK_DIR point into tmp_path, with
stub commands first on PATH. The systemctl stub reports alfred@finance with
the status in $STATUS_FILE and every other unit active; the claude stub
touches a marker file.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "alfred-watchdog.sh"

SYSTEMCTL = """\
#!/bin/bash
echo "$*" >> "$CALLS_FILE"
case "$*" in
  *is-active*alfred@finance.service*) cat "$STATUS_FILE" ;;
  *is-active*) echo active ;;
  *) echo "stub: $*" ;;
esac
"""


class Harness:
    def __init__(self, tmp: Path):
        self.inbox = tmp / "inbox"
        self.marker = tmp / "claude-was-run"
        self.status = tmp / "status"
        self.calls = tmp / "calls"
        self.calls.touch()
        self.state = tmp / "state"
        (self.state / "ollama-game-guard").mkdir(parents=True)
        (self.state / "ollama-game-guard" / "mode").write_text("off\n")
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        for name, text in {
            "systemctl": SYSTEMCTL,
            "claude": f'#!/bin/bash\ntouch "{self.marker}"\n',
            "journalctl": "#!/bin/bash\n",
            "sleep": "#!/bin/bash\n/usr/bin/env -i /bin/sleep 1.05\n",
        }.items():
            (bin_dir / name).write_text(text)
            (bin_dir / name).chmod(0o755)

        text = SCRIPT.read_text()
        for var, value in {"INBOX": self.inbox, "WORK_DIR": tmp / "repo"}.items():
            text, n = re.subn(rf'(?m)^{var}=".*"$', f'{var}="{value}"', text)
            assert n == 1, f"{var}= line not found; refusing to run against live paths"
        self.script = tmp / "watchdog.sh"
        self.script.write_text(text)
        self.env = {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "HOME": str(tmp),
            "XDG_STATE_HOME": str(self.state),
            "STATUS_FILE": str(self.status),
            "CALLS_FILE": str(self.calls),
        }

    def run(self, status: str) -> str:
        self.status.write_text(status + "\n")
        r = subprocess.run(["bash", str(self.script)], env=self.env,
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout

    def notes(self, kind: str) -> list[str]:
        return [p.read_text() for p in sorted(self.inbox.glob(f"alfred-watchdog-{kind}-*.md"))]


@pytest.fixture
def wd(tmp_path):
    return Harness(tmp_path)


def test_three_failed_runs_write_one_note_and_never_run_claude(wd):
    for _ in range(3):
        assert "Failed=1" in wd.run("failed")

    assert not wd.marker.exists(), "watchdog ran claude"
    alerts = wd.notes("alert")
    assert len(alerts) == 1
    assert "alfred@finance" in alerts[0]
    # The restart is still attempted on every run.
    assert wd.calls.read_text().count("start alfred@finance.service") == 3


def test_recovery_is_noted_once_and_ends_the_incident(wd):
    wd.run("failed")
    wd.run("active")
    wd.run("active")
    recovered = wd.notes("recovered")
    assert len(recovered) == 1
    assert "alfred@finance" in recovered[0]
    assert len(wd.notes("alert")) == 1

    wd.run("failed")            # a new incident alerts again
    assert len(wd.notes("alert")) == 2


def test_healthy_run_writes_nothing(wd):
    wd.run("active")
    assert not wd.inbox.exists() or not list(wd.inbox.iterdir())


def test_script_has_no_permission_bypass():
    assert "dangerously-skip-permissions" not in SCRIPT.read_text()
