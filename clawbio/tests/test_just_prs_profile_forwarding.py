"""`clawbio run just-prs --profile curated|all` forwards the flag to the skill (#1081).

just-prs's own --profile picks the PRS curation scope. The runner must not reject it
along with the retired patient profiles, which other genomics skills refuse.
"""
from __future__ import annotations

import pytest

from clawbio import cli


def _drive_main(monkeypatch, argv):
    """Run ``cli.main()`` with ``run_skill`` stubbed; return the kwargs it was called with."""
    captured: dict[str, object] = {}

    def fake_run_skill(**kwargs):
        captured.update(kwargs)
        return {
            "output_dir": kwargs.get("output_dir"),
            "success": True,
            "exit_code": 0,
            "stdout": "",
            "stderr": "",
            "duration_seconds": 0,
            "files": [],
        }

    monkeypatch.setattr(cli, "run_skill", fake_run_skill)
    monkeypatch.setattr(cli.sys, "argv", argv)
    with pytest.raises(SystemExit):
        cli.main()
    return captured


@pytest.mark.parametrize("skill", ["just-prs", "just-prs-mcp"])
@pytest.mark.parametrize("profile", ["curated", "all"])
def test_just_prs_profile_reaches_the_skill(monkeypatch, tmp_path, skill, profile):
    argv = ["clawbio", "run", skill, "--demo", "--profile", profile, "--output", str(tmp_path / "out")]

    called = _drive_main(monkeypatch, argv)

    extra = list(called["extra_args"] or [])
    assert extra[extra.index("--profile") + 1] == profile


def test_just_prs_profile_is_forwarded_by_run_skill(monkeypatch, tmp_path):
    """Through the real run_skill: the allowlist passes --profile curated on to the script."""
    captured: dict[str, list[str]] = {}

    def fake_subprocess_run(cmd, *args, **kwargs):
        captured["cmd"] = list(cmd)
        return type("Done", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(cli.subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(
        cli.sys, "argv", ["clawbio", "run", "just-prs", "--demo", "--profile", "curated", "--output", str(tmp_path / "out")]
    )
    with pytest.raises(SystemExit):
        cli.main()

    cmd = captured["cmd"]
    assert cmd[cmd.index("--profile") + 1] == "curated"
