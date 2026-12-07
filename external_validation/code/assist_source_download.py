"""Use the workstation route for missing public ranges; retain the server's completed blocks."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/data/gja/virtual_cell_external_validation_20261203"
CONNECTION = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "IPQoS=none", "-o", "KexAlgorithms=curve25519-sha256"]
SSH = ["ssh", *CONNECTION, "huawei-pcos"]
BLOCK = 4 * 1024 * 1024


def ssh_script(code):
    result = subprocess.run(SSH + ["python3", "-"], input=code, text=True, capture_output=True, check=True)
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        raise ValueError("Use at most eight source connections")
    plan = json.loads((ROOT / "sources/download_plan.json").read_text())
    source_study = {"TCDD2022": "GSE184506", "Wu2022": "GSE150062"}.get(args.study, args.study)
    choices = [item for item in plan["files"] if item["study"] == source_study and item["path"].endswith((".mtx.gz", ".h5"))]
    if not choices:
        raise ValueError("No declared matrix source for this study")
    for item in choices:
        relative = item["path"]
        code = "\n".join([
            "import pathlib,json",
            f"root=pathlib.Path({REMOTE!r})",
            f"name={relative!r}",
            "status=json.loads((root/'sources/download_status.json').read_text())['files'][name]",
            "target=root/name",
            f"block={BLOCK}",
            "length=status.get('total_bytes',status.get('bytes'))",
            "parts=target.parent/(target.name+'.segments')",
            "present=[int(p.stem) for p in parts.glob('*.bin') if p.stem.isdigit() and p.stat().st_size==min(block,length-int(p.stem)*block)]",
            "print(json.dumps(dict(length=length,present=present,complete=target.exists())))",
        ])
        inventory = ssh_script(code)
        if inventory["complete"]:
            print(json.dumps(dict(source=relative, status="SERVER_ALREADY_HAS_FILE")), flush=True)
            continue
        length = int(inventory["length"])
        if item.get("bytes") is not None and item["bytes"] != length:
            raise ValueError("Declared source length disagrees with server")
        count = (length + BLOCK - 1) // BLOCK
        missing = sorted(set(range(count)) - set(inventory["present"]))
        local = ROOT / "raw/workstation_assist" / args.study / (Path(relative).name + ".segments")
        local.mkdir(parents=True, exist_ok=True)
        started = time.time()
        print(json.dumps(dict(source=relative, missing_blocks=len(missing), source_bytes=length)), flush=True)

        def fetch(index):
            start, stop = index * BLOCK, min(length, (index + 1) * BLOCK)
            target = local / f"{index:06d}.bin"
            expected = stop - start
            if not target.exists() or target.stat().st_size != expected:
                for attempt in range(6):
                    try:
                        request = urllib.request.Request(item["url"], headers={
                            "Range": f"bytes={start}-{stop-1}",
                            "User-Agent": "VirtualCell-BenchMaker public-source acquisition",
                        })
                        with urllib.request.urlopen(request, timeout=45) as response:
                            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{stop-1}/{length}":
                                raise ValueError("Source did not return the exact requested range")
                            data = response.read()
                        if len(data) != expected:
                            raise ValueError("Incomplete range")
                        partial = target.with_suffix(".partial")
                        partial.write_bytes(data)
                        partial.replace(target)
                        break
                    except urllib.error.HTTPError as exc:
                        if attempt == 5 or exc.code not in (429, 500, 502, 503, 504):
                            raise
                        delay = exc.headers.get("Retry-After", "60" if exc.code == 429 else str(2 ** (attempt + 1)))
                        time.sleep(int(delay) if delay.isdigit() else 60)
                    except (TimeoutError, urllib.error.URLError):
                        if attempt == 5:
                            raise
                        time.sleep(2 ** (attempt + 1))
            return dict(index=index, bytes=expected, sha256=hashlib.sha256(target.read_bytes()).hexdigest())

        records = []
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for future in as_completed([executor.submit(fetch, index) for index in missing]):
                records.append(future.result())
                if len(records) % 10 == 0 or len(records) == len(missing):
                    print(json.dumps(dict(blocks=len(records), total=len(missing), seconds=time.time()-started)), flush=True)
        receipt = dict(source=item, source_bytes=length, block_bytes=BLOCK, blocks=records,
                       acquisition_route="Public original source via workstation; no replacement dataset",
                       acquired_utc=datetime.now(timezone.utc).isoformat())
        manifest = local.parent / "manifest.json"
        manifest.write_text(json.dumps(receipt, indent=2))
        archive = local.parent / (Path(relative).name + ".assist.tar")
        with tarfile.open(archive, "w") as bundle:
            bundle.add(manifest, arcname="manifest.json")
            for record in records:
                name = f"{record['index']:06d}.bin"
                bundle.add(local / name, arcname=name)
        remote_archive = REMOTE + "/incoming/" + archive.name
        subprocess.run(SSH + ["mkdir", "-p", REMOTE + "/incoming"], check=True, capture_output=True)
        subprocess.run(["scp", "-q", *CONNECTION, str(archive),
                        "huawei-pcos:" + remote_archive], check=True)
        subprocess.run(SSH + ["python3", REMOTE + "/code/ingest_workstation_ranges.py", "--archive", remote_archive], check=True)


if __name__ == "__main__":
    main()
