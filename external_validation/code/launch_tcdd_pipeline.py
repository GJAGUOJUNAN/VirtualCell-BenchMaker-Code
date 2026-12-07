"""Launch only this extension's native mouse validation as a durable, uniquely identified process."""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = str(ROOT / "code/run_tcdd_pipeline.py")
PYTHON = "/home/gja/最终版_Benchmark_运行环境/envs/vc_scnode/bin/python"


def main():
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            args = [part.decode() for part in (proc / "cmdline").read_bytes().split(b"\0") if part]
            if SCRIPT in args:
                raise SystemExit(f"Existing owned pipeline remains active: {proc.name}")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
    (ROOT / "logs").mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8", MKL_NUM_THREADS="8")
    with (ROOT / "logs/tcdd_pipeline.log").open("a") as log:
        process = subprocess.Popen([PYTHON, "-u", SCRIPT], cwd=ROOT, env=env,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    receipt = dict(pid=process.pid, launched_unix=time.time(), script=SCRIPT,
                   start_ticks=(Path("/proc") / str(process.pid) / "stat").read_text().rsplit(")", 1)[1].split()[19],
                   scope="New external18-mouse CellOT validation only; three folds and three seeds")
    (ROOT / "sources/tcdd_pipeline_process.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
