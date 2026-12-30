"""Keep the documented CLI examples in sync with the argparse definitions.

Users copy the README quickstart commands verbatim, so a flag the CLI no longer
accepts makes the documented command fail at startup with "unrecognized
arguments". The parsers cannot be imported on CPU (they pull in ray/vllm), so
the accepted flags are read from the CLI sources with ``ast`` instead.
"""

import ast
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CLI_DIR = ROOT / "openrlhf" / "cli"
DOCS = ["README.md", "README_zh.md", "README_ja.md"]

CLI_MARKER = re.compile(r"openrlhf\.cli\.(\w+)")
FLAG = re.compile(r"(?<![-\w])(--[A-Za-z][A-Za-z0-9_.\-]*)")
BASH_BLOCK = re.compile(r"```bash\n(.*?)```", re.DOTALL)


def _prefixes(tree):
    """Return the values a `prefix` loop variable iterates over."""
    values = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == "prefix":
            if isinstance(node.iter, (ast.Tuple, ast.List)):
                values.update(e.value for e in node.iter.elts if isinstance(e, ast.Constant))
    return values


def _accepted_flags(path):
    """Collect every `--flag` the argparse parser in `path` accepts."""
    tree = ast.parse(path.read_text())
    prefixes = _prefixes(tree)
    flags = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr != "add_argument" or not node.args:
            continue
        first = node.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            flags.add(first.value)
        elif isinstance(first, ast.JoinedStr):
            template = "".join(v.value if isinstance(v, ast.Constant) else "{prefix}" for v in first.values)
            flags.update(template.replace("{prefix}", p) for p in prefixes)
    return flags


def _flags_in(text):
    """Return the `--flags` mentioned in `text`."""
    return {m.group(1) for m in FLAG.finditer(text)}


def _documented_commands(text):
    """Yield (module, flags) for every documented `openrlhf.cli.<module>` command.

    Only the flags that follow the module marker belong to the CLI; everything
    before it (e.g. `deepspeed --module`, `ray job submit --address`) is a
    launcher option.
    """
    for block in BASH_BLOCK.findall(text):
        lines = block.splitlines()
        for index, line in enumerate(lines):
            marker = CLI_MARKER.search(line)
            if not marker:
                continue
            module = marker.group(1)
            segments = [line[marker.end() :]]
            end = index
            while segments[-1].rstrip().endswith("\\"):
                end += 1
                if end >= len(lines):
                    break
                segments.append(lines[end])
            flags = set()
            for segment in segments:
                flags |= _flags_in(segment)
            # Option lists commented out below the command document the same CLI.
            for comment in lines[end + 1 :]:
                if not comment.strip().startswith("#"):
                    break
                flags |= _flags_in(comment)
            yield module, flags


@pytest.mark.parametrize("doc", DOCS)
def test_documented_cli_examples_use_accepted_flags(doc):
    path = ROOT / doc
    if not path.exists():
        pytest.skip(f"{doc} is not part of this checkout")

    unknown = []
    for module, flags in _documented_commands(path.read_text()):
        accepted = _accepted_flags(CLI_DIR / f"{module}.py")
        assert accepted, f"no argparse options found for openrlhf.cli.{module}"
        unknown.extend(f"{doc}: --{flag[2:]} is not accepted by openrlhf.cli.{module}" for flag in flags - accepted)

    assert not unknown, "documented CLI examples use flags the CLI does not accept:\n" + "\n".join(unknown)


@pytest.mark.parametrize("script", ["train_nonrl_slurm.sh", "train_ppo_ray_slurm.sh"])
@pytest.mark.parametrize("exit_code", [0, 17, 137])
def test_slurm_launchers_preserve_training_exit_status(tmp_path, monkeypatch, script, exit_code):
    work = tmp_path / "examples" / "scripts"
    work.mkdir(parents=True)
    source = ROOT / "examples" / "scripts"
    launcher = work / script
    launcher.write_text((source / script).read_text().replace("<OPENRLHF_ROOT_PATH>", str(tmp_path)))
    (work / "train_dpo_llama.sh").write_text((source / "train_dpo_llama.sh").read_text())

    # Execute the real launchers; replace only the cluster boundary and startup waits.
    commands = {
        "scontrol": "printf 'node-0\\nnode-1\\n'",
        "sleep": "exit 0",
        "srun": 'case "$*" in *"ray start"*) exit 0;; esac\nprintf "training-step\\n"\nexit "$TRAINING_EXIT_CODE"',
    }
    for name, body in commands.items():
        command = work / name
        command.write_text("#!/bin/bash\n" + body + "\n")
        command.chmod(0o755)
    monkeypatch.setenv("PATH", str(work) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("TRAINING_EXIT_CODE", str(exit_code))
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node-[0-1]")
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "2")
    monkeypatch.setenv("SLURM_NNODES", "2")
    monkeypatch.setenv("SLURM_PROCID", "0")

    result = subprocess.run(["bash", str(launcher)], cwd=work, capture_output=True, text=True, timeout=10)

    assert result.returncode == exit_code, result.stderr
    log = next(work.rglob("*.log")).read_text()
    assert "training-step" in log
    assert "Job 123 stopped" in log


@pytest.mark.parametrize(
    "source,parser",
    [
        ("cli/train_sft.py", "train_sft"),
        ("cli/train_rm.py", "train_rm"),
        ("cli/train_dpo.py", "train_dpo"),
        ("cli/train_ppo_ray.py", "train_ppo_ray"),
        ("utils/agent.py", "train_ppo_ray"),
    ],
)
def test_flags_named_in_messages_are_accepted(source, parser):
    """A warning or error that names a renamed flag sends users to an option the CLI rejects."""
    tree = ast.parse((ROOT / "openrlhf" / source).read_text())
    mentioned = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            mentioned |= {flag.rstrip(".") for flag in _flags_in(node.value)}
    unknown = mentioned - _accepted_flags(CLI_DIR / f"{parser}.py")
    assert not unknown, f"{source} mentions flags that openrlhf.cli.{parser} does not accept: {sorted(unknown)}"
