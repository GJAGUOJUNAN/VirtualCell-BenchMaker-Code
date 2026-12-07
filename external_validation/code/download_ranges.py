"""Bounded parallel, resumable HTTP range downloads of the declared public inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    root = args.root.resolve()
    plan = json.loads((root / "sources/download_plan.json").read_text())
    state, lock = {}, threading.Lock()
    start_time = time.time()
    chunk_bytes = 4*1024*1024
    headers = {"User-Agent":"VirtualCell-BenchMaker academic input acquisition"}

    def save(name, **values):
        with lock:
            state[name] = dict(state.get(name, {}), **values)
            result = dict(updated_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
                          elapsed_seconds=time.time()-start_time, workers=args.workers, files=state)
            path = root / "sources/download_status.json"
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2))
            temp.replace(path)

    def verify(item, path):
        digests = {name:hashlib.new(name) for name in ("md5", "sha256")}
        with path.open("rb") as handle:
            while block := handle.read(8*1024*1024):
                for digest in digests.values():
                    digest.update(block)
        if item.get("checksum"):
            algorithm, expected = item["checksum"].split(":",1)
            if digests[algorithm].hexdigest() != expected:
                raise ValueError("Original repository checksum mismatch")
        if item.get("bytes") is not None and path.stat().st_size != item["bytes"]:
            raise ValueError("Original repository file length mismatch")
        if item["path"].endswith(".gz"):
            with path.open("rb") as handle:
                if handle.read(2) != b"\x1f\x8b":
                    raise ValueError("Expected gzip payload")
        return {name:digest.hexdigest() for name,digest in digests.items()}

    def prepare(item):
        name = item["path"]
        target = root / name
        if not target.resolve().is_relative_to(root / "raw"):
            raise ValueError("Target must remain inside raw/")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            hashes = verify(item, target)
            save(name, status="DOWNLOADED", bytes=target.stat().st_size, **hashes)
            return None
        length = item.get("bytes")
        if length is None:
            request = urllib.request.Request(item["url"], headers={**headers,"Range":"bytes=0-0"})
            with urllib.request.urlopen(request, timeout=35) as response:
                if response.status != 206:
                    raise ValueError("Source does not support safe byte-range downloads")
                length = int(response.headers["Content-Range"].rsplit("/",1)[1])
                if len(response.read()) != 1:
                    raise ValueError("Length probe returned an unexpected range")
        if not 0 < length < 20*1024**3:
            raise ValueError("Unexpected public input size")
        pieces = target.parent / (target.name + ".segments")
        pieces.mkdir(exist_ok=True)
        count = (length+chunk_bytes-1)//chunk_bytes
        old = target.with_suffix(target.suffix+".part")
        # Preserve complete blocks from the earlier sequential download.
        if old.exists():
            with old.open("rb") as handle:
                for index in range(min(count, old.stat().st_size//chunk_bytes)):
                    path = pieces / f"{index:06d}.bin"
                    if not path.exists():
                        block = handle.read(chunk_bytes)
                        if len(block) != chunk_bytes:
                            break
                        path.write_bytes(block)
                    else:
                        handle.seek(chunk_bytes,1)
        done = sum(p.stat().st_size for p in pieces.glob("*.bin"))
        save(name, status="DOWNLOADING", bytes=done, total_bytes=length, url=item["url"])
        return dict(item=item, target=target, pieces=pieces, count=count, length=length, done=done)

    work = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(prepare, item):item for item in plan["files"]}
        for future in as_completed(futures):
            item = futures[future]
            try:
                prepared = future.result()
                if prepared:
                    work.append(prepared)
            except Exception as exc:
                save(item["path"], status="UNRESOLVED", error=str(exc), url=item["url"])

    progress_lock = threading.Lock()

    def assemble(record):
        item, name = record["item"], record["item"]["path"]
        partial = record["target"].with_suffix(record["target"].suffix+".assembled")
        with partial.open("wb") as handle:
            for index in range(record["count"]):
                with (record["pieces"] / f"{index:06d}.bin").open("rb") as segment_file:
                    shutil.copyfileobj(segment_file, handle, 4*1024*1024)
        hashes = verify(item, partial)
        if partial.stat().st_size != record["length"]:
            raise ValueError("Assembled length mismatch")
        partial.replace(record["target"])
        save(name, status="DOWNLOADED", bytes=record["length"], **hashes)
        print(json.dumps(dict(file=name, status="DOWNLOADED")), flush=True)

    for record in work:
        if record["done"] == record["length"]:
            assemble(record)

    def segment(record, index):
        item = record["item"]
        name = item["path"]
        path = record["pieces"] / f"{index:06d}.bin"
        first = index*chunk_bytes
        last = min(record["length"], first+chunk_bytes)-1
        expected = last-first+1
        if path.exists():
            if path.stat().st_size != expected:
                raise ValueError("Cached segment length mismatch")
            return
        partial = path.with_suffix(".partial")
        for attempt in range(4):
            try:
                offset = partial.stat().st_size if partial.exists() else 0
                if offset > expected:
                    raise ValueError("Partial range exceeds expected segment")
                if offset < expected:
                    begin = first+offset
                    request = urllib.request.Request(item["url"], headers={**headers,"Range":f"bytes={begin}-{last}"})
                    with urllib.request.urlopen(request, timeout=45) as response:
                        if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {begin}-{last}/"):
                            raise ValueError("Server returned a different byte range")
                        with partial.open("ab") as handle:
                            while block := response.read(128*1024):
                                handle.write(block)
                if partial.stat().st_size != expected:
                    raise ValueError("Incomplete segment")
                partial.replace(path)
                with progress_lock:
                    record["done"] += expected
                    done = record["done"]
                save(name, bytes=done)
                print(json.dumps(dict(file=name, bytes=done, total_bytes=record["length"])), flush=True)
                if done == record["length"]:
                    assemble(record)
                return
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2*(attempt+1))

    failures = set()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        tasks = {}
        # Round-robin file blocks so one very large source cannot starve other tracks.
        for index in range(max((row["count"] for row in work), default=0)):
            for record in work:
                if index < record["count"]:
                    tasks[executor.submit(segment, record, index)] = record
        for future in as_completed(tasks):
            record = tasks[future]
            try:
                future.result()
            except Exception as exc:
                name = record["item"]["path"]
                failures.add(name)
                save(name, status="UNRESOLVED", error=str(exc))

    for record in work:
        item = record["item"]
        name = item["path"]
        if name in failures:
            continue
        if not record["target"].exists():
            assemble(record)
    if any(value["status"] != "DOWNLOADED" for value in state.values()):
        raise SystemExit("Some sources remain unresolved; partial blocks are retained")


if __name__ == "__main__":
    main()
