"""Validate additional exact source ranges and assemble the same original matrix on the server."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]


def digest(path, algorithm="sha256"):
    result = hashlib.new(algorithm)
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    if not args.archive.resolve().is_relative_to(ROOT / "incoming"):
        raise ValueError("Bundle must stay in this extension's incoming directory")
    with tarfile.open(args.archive) as archive:
        receipt = json.load(archive.extractfile("manifest.json"))
        item = receipt["source"]
        plan = json.loads((ROOT / "sources/download_plan.json").read_text())
        assert item in plan["files"]
        target = ROOT / item["path"]
        assert target.resolve().is_relative_to(ROOT / "raw")
        length, block = receipt["source_bytes"], receipt["block_bytes"]
        assert block == 4 * 1024 * 1024 and length > 0
        parts = target.parent / (target.name + ".segments")
        parts.mkdir(parents=True, exist_ok=True)
        for record in receipt["blocks"]:
            index = record["index"]
            assert isinstance(index, int) and 0 <= index < (length + block - 1) // block
            name = f"{index:06d}.bin"
            data = archive.extractfile(name).read()
            assert len(data) == record["bytes"] == min(block, length - index * block)
            assert hashlib.sha256(data).hexdigest() == record["sha256"]
            destination = parts / name
            if destination.exists():
                assert digest(destination) == record["sha256"], "Server and workstation source bytes disagree"
            else:
                partial = destination.with_suffix(".workstation_tmp")
                partial.write_bytes(data)
                partial.replace(destination)
    missing = [index for index in range((length + block - 1) // block)
               if not (parts / f"{index:06d}.bin").exists()]
    if missing:
        raise RuntimeError(f"Still missing {len(missing)} original source blocks")
    assembled = target.with_suffix(target.suffix + ".workstation_assembled")
    with assembled.open("wb") as output:
        for index in range((length + block - 1) // block):
            part = parts / f"{index:06d}.bin"
            assert part.stat().st_size == min(block, length - index * block)
            with part.open("rb") as handle:
                shutil.copyfileobj(handle, output)
    assert assembled.stat().st_size == length
    if item.get("checksum"):
        algorithm, expected = item["checksum"].split(":", 1)
        assert digest(assembled, algorithm) == expected
    if target.suffix == ".gz":
        with gzip.open(assembled, "rb") as handle:
            while handle.read(8 * 1024 * 1024):
                pass
    checksum = digest(assembled)
    if target.exists():
        assert digest(target) == checksum
        assembled.unlink()
    else:
        assembled.replace(target)
    result = dict(status="SOURCE_READY", path=item["path"], bytes=length, sha256=checksum,
                  gzip_crc_verified=target.suffix == ".gz", original_declared_checksum_verified=bool(item.get("checksum")),
                  completed_unix=time.time(), reused_server_blocks=True)
    (ROOT / "sources" / (item["study"] + "_workstation_acquisition_receipt.json")).write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
