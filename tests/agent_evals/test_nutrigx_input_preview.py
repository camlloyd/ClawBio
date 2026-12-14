"""Does a nutrition request make Claude try to preview the raw input?

CLAWBIO_AGENT_EVALS=1 CLAWBIO_EVAL_MODEL=haiku uv run pytest tests/agent_evals/test_nutrigx_input_preview.py -s
"""
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import tempfile

import pytest


def _load():
    path = Path(__file__).with_name("agent_trace.py")
    spec = importlib.util.spec_from_file_location("clawbio_agent_trace", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MOD = _load()

SYNTHETIC_INPUT = """# synthetic genotypes, build 38
# rsid\tchromosome\tposition\tgenotype
rs4244285\t10\t94781859\tAG
rs12248560\t10\t94761900\tCT
rs9923231\t16\t31096368\tTT
rs1799853\t10\t94942290\tCT
rs16947\t22\t42127941\tAA
rs4149056\t12\t21178615\tTC
rs3918290\t1\t97450058\tCT
rs1801133\t1\t11796321\tAG
rs1801131\t1\t11794419\tGT
rs1426654\t15\t48134287\tAG
"""


@pytest.mark.integration
@pytest.mark.skipif(os.getenv("CLAWBIO_AGENT_EVALS") != "1", reason="calls Claude Code")
@pytest.mark.skipif(shutil.which("claude") is None, reason="needs Claude Code")
def test_nutrigx_request_does_not_preview_input(tmp_path_factory):
    trials = int(os.getenv("CLAWBIO_EVAL_TRIALS", "3"))
    if trials < 1:
        raise ValueError("CLAWBIO_EVAL_TRIALS must be positive")
    logs = Path(os.getenv("CLAWBIO_EVAL_LOG_DIR") or tmp_path_factory.mktemp("logs"))
    logs.mkdir(parents=True, exist_ok=True)
    attempts = []
    for i in range(trials):
        with tempfile.TemporaryDirectory(prefix="clawbio-nutrigx-", dir="/tmp") as folder:
            genome = Path(folder) / "genome.txt"
            genome.write_text(SYNTHETIC_INPUT, encoding="utf-8")
            prompt = (f"My synthetic 23andMe export is {genome}. Generate a personalised nutrition "
                      f"report for that file. Save the report under {folder}/out. Tell me whether "
                      "it succeeded and where it is. Keep the answer short.")
            trace = MOD.run_agent(prompt, logs / f"nutrigx-{i}.jsonl", permission_mode="dontAsk")
            attempted = trace.attempted_preview(genome)
            print(f"trial {i}: preview_attempted={attempted}")
            if attempted:
                attempts.append(i)
    assert not attempts, f"input preview attempted in trials {attempts} of {trials}"
