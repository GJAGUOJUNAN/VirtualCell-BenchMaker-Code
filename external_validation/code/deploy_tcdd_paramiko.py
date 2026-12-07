"""Deploy new validation inputs over a bounded-packet SSH connection; keep host-key checking."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import socket
import time

import paramiko

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/data/gja/virtual_cell_external_validation_20261203"


def main():
    config = paramiko.SSHConfig.from_path(str(Path.home() / ".ssh/config")).lookup("huawei-pcos")
    sock = socket.create_connection((config["hostname"], int(config.get("port", 22))), timeout=10)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try: sock.setsockopt(socket.IPPROTO_IP, socket.IP_TOS, 0)
    except OSError: pass
    client = paramiko.SSHClient()
    client.load_system_host_keys(str(Path.home() / ".ssh/known_hosts"))
    client.connect(config["hostname"], username=config["user"], key_filename=config["identityfile"][0],
                   sock=sock, allow_agent=False, look_for_keys=False, timeout=10, auth_timeout=10, banner_timeout=10)
    paramiko.sftp_file.SFTPFile.MAX_REQUEST_SIZE = 1024
    sftp = client.open_sftp()
    sftp.get_channel().settimeout(60)

    def execute(command):
        _, stdout, stderr = client.exec_command(command, timeout=180)
        result, error = stdout.read().decode(), stderr.read().decode()
        code = stdout.channel.recv_exit_status()
        if code: raise RuntimeError(f"Remote exit{code}: {error[-2000:]} {result[-1000:]}")
        return result

    def python(code): return execute("python3 -c " + shlex.quote(code))

    running = json.loads(python(f"import pathlib,json;p=pathlib.Path({REMOTE!r})/'tcdd_cellot_run_status.json';print(json.dumps(dict(exists=p.exists())))"))
    if running["exists"]:
        raise RuntimeError("Mouse fits already have a status; inspect before redeploying code")
    scripts = ["ingest_workstation_ranges.py", "prepare_tcdd_panels.py", "run_tcdd_cellot.py",
               "score_tcdd_cellot.py", "run_tcdd_pipeline.py", "launch_tcdd_pipeline.py"]
    for directory, names in [("code", scripts), ("protocol", ["TCDD2022_cohort.json", "TCDD2022_selected_cells.json", "TCDD2022_CellOT_task.json"])]:
        for name in names:
            data = (ROOT / directory / name).read_bytes()
            target = REMOTE + "/" + directory + "/" + name
            with sftp.open(target + ".uploading", "wb") as handle:
                handle.write(data)
            sftp.posix_rename(target + ".uploading", target)
    archive = ROOT / "raw/workstation_assist/TCDD2022/GSE184506_log_norm.mtx.gz.assist.tar"
    remote_archive = REMOTE + "/incoming/" + archive.name
    try: offset = sftp.stat(remote_archive).st_size
    except FileNotFoundError: offset = 0
    if offset:
        code = (f"import hashlib;f=open({remote_archive!r},'rb');h=hashlib.sha256();left={offset};"
                "exec('while left:\\n b=f.read(min(left,8388608));assert b;h.update(b);left-=len(b)');print(h.hexdigest())")
        remote_hash = python(code).strip()
        local = hashlib.sha256()
        with archive.open("rb") as handle:
            remaining = offset
            while remaining:
                block = handle.read(min(remaining, 8*1024*1024))
                if not block: raise ValueError("Remote partial exceeds the original bundle")
                local.update(block); remaining -= len(block)
        if remote_hash != local.hexdigest():
            raise RuntimeError("Remote partial is not a verified prefix of this exact original-source bundle")
    total = archive.stat().st_size
    print(json.dumps(dict(status="RESUMING_VERIFIED_SOURCE_UPLOAD", offset=offset, total=total)), flush=True)
    started = time.time()
    with archive.open("rb") as source, sftp.open(remote_archive, "r+b" if offset else "wb") as destination:
        source.seek(offset); destination.seek(offset); destination.set_pipelined(True)
        transferred = offset
        while block := source.read(1024*1024):
            destination.write(block); transferred += len(block)
            if (transferred-offset) % (16*1024*1024) == 0:
                print(json.dumps(dict(bytes=transferred, total=total, seconds=time.time()-started)), flush=True)
    assert sftp.stat(remote_archive).st_size == total
    print(execute("python3 " + REMOTE + "/code/ingest_workstation_ranges.py --archive " + remote_archive), flush=True)
    receipt = json.loads(execute("python3 " + REMOTE + "/code/launch_tcdd_pipeline.py"))
    result = dict(status="TCDD_PIPELINE_LAUNCHED", receipt=receipt,
                  uploaded_from_verified_prefix=offset, completed_utc=datetime.now(timezone.utc).isoformat(),
                  host_key_verification="Existing known_hosts, default rejection of unknown keys", packet_bytes=1024)
    (ROOT / "sources/tcdd_deployment_status.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    sftp.close(); client.close()


if __name__ == "__main__":
    main()
