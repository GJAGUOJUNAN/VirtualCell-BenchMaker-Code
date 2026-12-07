"""Send only missing original source blocks with acknowledged small SSH writes."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shlex
import socket
import threading
import time

import paramiko

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/data/gja/virtual_cell_external_validation_20261203"
CONFIG = paramiko.SSHConfig.from_path(str(Path.home()/".ssh/config")).lookup("huawei-pcos")
paramiko.sftp_file.SFTPFile.MAX_REQUEST_SIZE = 1024


def connect():
    sock = socket.create_connection((CONFIG["hostname"], int(CONFIG.get("port", 22))), timeout=10)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    client = paramiko.SSHClient(); client.load_system_host_keys(str(Path.home()/".ssh/known_hosts"))
    client.connect(CONFIG["hostname"], username=CONFIG["user"], key_filename=CONFIG["identityfile"][0], sock=sock,
                   allow_agent=False, look_for_keys=False, timeout=10, auth_timeout=10, banner_timeout=10)
    return client


def execute(client, command):
    _, stdout, stderr = client.exec_command(command, timeout=180)
    output, error = stdout.read().decode(), stderr.read().decode()
    code = stdout.channel.recv_exit_status()
    if code: raise RuntimeError(f"Remote exit{code}: {error[-2000:]} {output[-500:]}")
    return output


def main():
    local = ROOT / "raw/workstation_assist/TCDD2022"
    manifest = json.loads((local/"manifest.json").read_text())
    records = {item["index"]: item for item in manifest["blocks"]}
    client = connect()
    code = (f"import pathlib,json;r=pathlib.Path({REMOTE!r});p=r/'raw/GSE184506/GSE184506_log_norm.mtx.gz';"
            "b=4194304;n=883218471;s=p.parent/(p.name+'.segments');"
            "print(json.dumps([i for i in range((n+b-1)//b) if not (s/f'{i:06d}.bin').exists()]))")
    missing = json.loads(execute(client, "python3 -c " + shlex.quote(code)))
    assert set(missing) <= set(records), "Workstation cache does not cover the remaining original source blocks"
    sftp = client.open_sftp(); sftp.get_channel().settimeout(30)
    source = ROOT / "code/assemble_tcdd_ranges.py"
    with sftp.open(REMOTE+"/code/assemble_tcdd_ranges.py", "wb") as output:
        output.write(source.read_bytes())
    sftp.close()
    status = dict(status="UPLOADING_MISSING_SOURCE_BLOCKS", missing_blocks=len(missing), completed=[],
                  transfer="1024-byte acknowledged writes, four bounded connections", started_unix=time.time())
    status_path = ROOT / "sources/tcdd_deployment_status.json"
    status_path.write_text(json.dumps(status, indent=2))
    clients, thread = [], threading.local()
    guard = threading.Lock()

    def worker(index):
        if not hasattr(thread, "client"):
            thread.client = connect(); thread.sftp = thread.client.open_sftp(); thread.sftp.get_channel().settimeout(30)
            with guard: clients.append(thread.client)
        record = records[index]
        path = local / "GSE184506_log_norm.mtx.gz.segments" / f"{index:06d}.bin"
        data = path.read_bytes()
        assert len(data) == record["bytes"] and hashlib.sha256(data).hexdigest() == record["sha256"]
        target = REMOTE+"/raw/GSE184506/GSE184506_log_norm.mtx.gz.segments/"+path.name
        temporary = target+".acknowledged_upload"
        started = time.time()
        with thread.sftp.open(temporary, "wb") as output:
            output.set_pipelined(False); output.write(data)
        assert thread.sftp.stat(temporary).st_size == len(data)
        thread.sftp.posix_rename(temporary, target)
        return dict(index=index, bytes=len(data), wall_seconds=time.time()-started)

    try:
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(worker, index) for index in missing]
            for future in as_completed(futures):
                result = future.result(); status["completed"].append(result)
                status_path.write_text(json.dumps(status, indent=2))
                print(json.dumps(dict(completed=len(status["completed"]), total=len(missing), **result)), flush=True)
    finally:
        for connection in clients: connection.close()
    print(execute(client, "python3 "+REMOTE+"/code/assemble_tcdd_ranges.py"), flush=True)
    receipt = json.loads(execute(client, "python3 "+REMOTE+"/code/launch_tcdd_pipeline.py"))
    status.update(status="TCDD_PIPELINE_LAUNCHED", receipt=receipt, completed_unix=time.time())
    status_path.write_text(json.dumps(status, indent=2)); print(json.dumps(receipt), flush=True)
    client.close()


if __name__ == "__main__": main()
