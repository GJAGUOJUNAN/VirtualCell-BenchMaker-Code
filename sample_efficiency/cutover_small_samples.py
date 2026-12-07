"""Replace only the three extension dispatchers and preserve in-flight model fits."""
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from resume_formal import QUEUES, native_paths, process_start, save, scheduling

ROOT = Path("/data/gja/virtual_cell_sample_efficiency_20261202")


def dispatchers():
    found = {}
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            args = [value.decode() for value in (proc / "cmdline").read_bytes().split(b"\0") if value]
            if (proc / "cwd").resolve() != ROOT or len(args) < 2:
                continue
        except (OSError, UnicodeError):
            continue
        if args[1] == "code/run_d065.py":
            name = "formal_30min"
        elif args[1] == "code/run_soskic_paired.py" and "--formal" in args:
            name = args[args.index("--formal") + 1]
        else:
            continue
        if name not in QUEUES:
            continue
        if name in found:
            raise RuntimeError(f"Multiple dispatchers for {name}")
        pid = int(proc.name)
        found[name] = dict(pid=pid, start_ticks=process_start(pid), args=args)
    if set(found) != set(QUEUES):
        raise RuntimeError(f"Expected all three original dispatchers, found {list(found)}")
    return found


def cutover():
    record_path = ROOT / "small_sample_cutover.json"
    if record_path.exists():
        raise RuntimeError("Cutover receipt already exists. Inspect it before running again.")
    plans = {name: scheduling(ROOT, name) for name in QUEUES}
    original = dispatchers()
    paused = []
    record = dict(utc=datetime.now(timezone.utc).isoformat(),
                  reason="User requested 6, 10, 20 independent biological samples only",
                  dispatchers=original, children={}, plans={k:v[0] for k,v in plans.items()})
    try:
        for item in original.values():
            if process_start(item["pid"]) != item["start_ticks"]:
                raise RuntimeError("Dispatcher identity changed before cutover")
            os.kill(item["pid"], signal.SIGSTOP)
            paused.append(item["pid"])
        time.sleep(.3)
        for name, old in original.items():
            mapping = {str(native_paths(ROOT / name, plans[name][0]["dataset"], job)[0])
                       for job in plans[name][1]}
            child_ids = set()
            for path in Path(f"/proc/{old['pid']}/task").glob("*/children"):
                child_ids.update(int(pid) for pid in path.read_text().split())
            for pid in child_ids:
                if process_start(pid) is None:
                    continue
                args = [x.decode() for x in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if x]
                output = Path(f"/proc/{pid}/cwd").resolve()
                if str(output) not in mapping or len(args) < 2 or output / "code" not in Path(args[1]).parents:
                    raise RuntimeError(f"Unexpected worker identity or sample size for pid {pid}")
                record["children"][str(output)] = dict(pid=pid, start_ticks=process_start(pid), args=args)
        save(record_path, record)
        # SIGTERM is sent only to the dispatcher. Its model processes keep their
        # open log files, CPU leases and checkpoints and are adopted by the new queue.
        for old in original.values():
            os.kill(old["pid"], signal.SIGTERM)
            os.kill(old["pid"], signal.SIGCONT)
            paused.remove(old["pid"])
        for _ in range(50):
            if all(process_start(v["pid"]) != v["start_ticks"] for v in original.values()):
                break
            time.sleep(.1)
        if any(process_start(v["pid"]) == v["start_ticks"] for v in original.values()):
            raise RuntimeError("An original dispatcher is still alive")
        record["resumers"] = {}
        for name in QUEUES:
            with (ROOT / f"{name}_small_samples.log").open("a", encoding="utf-8") as stream:
                proc = subprocess.Popen([sys.executable, str(ROOT / "code/resume_formal.py"),
                                         "--root", str(ROOT), "--cohort", name,
                                         "--cutover", str(record_path)],
                                        cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream,
                                        stderr=subprocess.STDOUT, start_new_session=True)
            record["resumers"][name] = dict(pid=proc.pid, start_ticks=process_start(proc.pid))
        save(record_path, record)
        time.sleep(2)
        for name, item in record["resumers"].items():
            if process_start(item["pid"]) != item["start_ticks"]:
                raise RuntimeError(f"New dispatcher exited early for {name}, inspect its log")
            queue = json.loads((ROOT / name / "queue_revised.json").read_text())
            if queue["fit_donors"] != [6, 10, 20]:
                raise RuntimeError("Unexpected size schedule")
        record["status"] = "THREE_SMALL_SAMPLE_DISPATCHERS_RUNNING"
        save(record_path, record)
        print(json.dumps({k:record[k] for k in ("status","plans","resumers")}, indent=2))
    finally:
        for pid in paused:
            if Path(f"/proc/{pid}").exists():
                os.kill(pid, signal.SIGCONT)


if __name__ == "__main__":
    cutover()
