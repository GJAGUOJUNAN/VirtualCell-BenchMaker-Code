"""Record the exact result payload only after GitHub main is read back and matches."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent


def main():
    local = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    remote = subprocess.check_output([
        'git', '-c', 'http.sslBackend=openssl', '-c', 'http.version=HTTP/1.1',
        '-c', 'http.lowSpeedLimit=1', '-c', 'http.lowSpeedTime=15',
        'ls-remote', 'origin', 'refs/heads/main'], cwd=REPO, text=True, timeout=45).split()[0]
    assert local == remote, 'Do not claim an unpublished local commit was received'
    path = ROOT / 'sources/github_sync_status.json'
    previous = path.read_bytes()
    receipt = dict(status='VERIFIED_EXTERNAL_RESULT_PAYLOAD',
                   repository='https://github.com/GJAGUOJUNAN/VirtualCell-BenchMaker',
                   payload_commit=local, last_verified_remote_commit=remote,
                   verified_utc=datetime.now(timezone.utc).isoformat(),
                   verification='Read GitHub refs/heads/main and compare to local payload HEAD',
                   scope='Fifteen scored models,105 new native fits, four rendered external figures, all per-unit errors, costs, protocols and actual executed source. Closing metadata can follow in a later commit.',
                   transport='Per-command OpenSSL TLS backend, certificate verification enabled; no global Git or SSH configuration changed',
                   full_training_replay='Requires original data, native repositories/environments, pretrained assets and retained checkpoints; standard-library offline score recomputation is included',
                   previous_sync_receipt_sha256=hashlib.sha256(previous).hexdigest(),
                   previous_failures='Windows Git schannel HTTPS attempts timed out; new result payload subsequently pushed with per-command OpenSSL backend')
    path.write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(status=receipt['status'], payload_commit=local)))


if __name__ == '__main__':
    main()
