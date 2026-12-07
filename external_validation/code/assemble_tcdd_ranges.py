"""Assemble exact original input blocks, validate gzip CRC, and record source provenance."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    target = ROOT / "raw/GSE184506/GSE184506_log_norm.mtx.gz"
    total, block = 883218471, 4*1024*1024
    parts = target.parent / (target.name + ".segments")
    temporary = target.with_suffix(target.suffix + ".verified_ranges")
    checksum = hashlib.sha256()
    with temporary.open("wb") as output:
        for index in range((total+block-1)//block):
            path = parts / f"{index:06d}.bin"
            assert path.stat().st_size == min(block, total-index*block)
            data = path.read_bytes(); checksum.update(data); output.write(data)
    assert temporary.stat().st_size == total
    with gzip.open(temporary, "rb") as handle:
        while handle.read(8*1024*1024): pass
    if target.exists():
        old = hashlib.sha256()
        with target.open("rb") as handle:
            while data := handle.read(8*1024*1024): old.update(data)
        assert old.hexdigest() == checksum.hexdigest()
        temporary.unlink()
    else:
        temporary.replace(target)
    result = dict(status="SOURCE_READY", path="raw/GSE184506/GSE184506_log_norm.mtx.gz", bytes=total,
                  sha256=checksum.hexdigest(), gzip_crc_verified=True, original_declared_checksum_verified=False,
                  completed_unix=time.time(), route="Reused server blocks plus exact workstation-downloaded missing public source ranges")
    (ROOT / "sources/GSE184506_workstation_acquisition_receipt.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__": main()
