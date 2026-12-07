"""Download declared public study inputs with resume, checksums and progress receipts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import threading
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    root = args.root.resolve()
    plan = json.loads((root / "sources/download_plan.json").read_text())
    state, lock = {}, threading.Lock()
    started = time.time()

    def save(name, values):
        with lock:
            state[name] = dict(state.get(name, {}), **values)
            content = dict(updated_utc=datetime.now(timezone.utc).isoformat(), pid=__import__("os").getpid(),
                           elapsed_seconds=time.time()-started, files=state)
            path = root / "sources/download_status.json"
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(content, indent=2))
            temp.replace(path)

    def run(item):
        relative = item["path"]
        path = root / relative
        if not path.resolve().is_relative_to(root / "raw"):
            raise ValueError("Download target must be within raw/")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".part")
        save(relative, dict(status="PENDING", url=item["url"], expected_bytes=item.get("bytes")))
        try:
            if not path.exists():
                for attempt in range(3):
                    try:
                        offset = partial.stat().st_size if partial.exists() else 0
                        headers = {"User-Agent":"VirtualCell-BenchMaker academic research"}
                        if offset:
                            headers["Range"] = f"bytes={offset}-"
                        request = urllib.request.Request(item["url"], headers=headers)
                        with urllib.request.urlopen(request, timeout=60) as response:
                            append = offset and response.status == 206
                            size = offset if append else 0
                            total = item.get("bytes")
                            if response.headers.get("Content-Length"):
                                declared = int(response.headers["Content-Length"]) + (offset if append else 0)
                                if total is not None and declared != total:
                                    raise ValueError("Declared and expected file size differ")
                                total = declared
                            last = 0
                            save(relative, dict(status="DOWNLOADING", bytes=size, total_bytes=total))
                            with partial.open("ab" if append else "wb") as handle:
                                while chunk := response.read(256*1024):
                                    handle.write(chunk)
                                    size += len(chunk)
                                    if size > 20*1024**3:
                                        raise ValueError("File exceeds 20 GiB limit")
                                    if time.monotonic()-last > 15:
                                        save(relative, dict(status="DOWNLOADING", bytes=size, total_bytes=total))
                                        print(json.dumps(dict(file=relative, bytes=size, total_bytes=total)), flush=True)
                                        last = time.monotonic()
                            if total is not None and size != total:
                                raise ValueError("Incomplete download")
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        time.sleep(2)
                target = partial
            else:
                target = path
            hashes = {name:hashlib.new(name) for name in ("sha256", "md5")}
            with target.open("rb") as handle:
                while chunk := handle.read(8*1024*1024):
                    for digest in hashes.values():
                        digest.update(chunk)
            checksum = item.get("checksum")
            if checksum:
                algorithm, expected = checksum.split(":",1)
                if hashes[algorithm].hexdigest() != expected:
                    raise ValueError("Original repository checksum mismatch")
            if item.get("bytes") is not None and target.stat().st_size != item["bytes"]:
                raise ValueError("Original repository length mismatch")
            if path.name.endswith(".gz"):
                with target.open("rb") as handle:
                    if handle.read(2) != b"\x1f\x8b":
                        raise ValueError("Expected gzip input; received a different payload")
            if target == partial:
                partial.replace(path)
            save(relative, dict(status="DOWNLOADED", bytes=path.stat().st_size,
                                sha256=hashes["sha256"].hexdigest(), md5=hashes["md5"].hexdigest()))
            print(json.dumps(dict(file=relative, status="DOWNLOADED")), flush=True)
        except Exception as exc:
            save(relative, dict(status="UNRESOLVED", error=str(exc)))
            print(json.dumps(dict(file=relative, status="UNRESOLVED", error=str(exc))), flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(run, plan["files"]))
    statuses = [row["status"] for row in state.values()]
    if any(value != "DOWNLOADED" for value in statuses):
        raise SystemExit("Some declared files remain unresolved; see download_status.json")


if __name__ == "__main__":
    main()
