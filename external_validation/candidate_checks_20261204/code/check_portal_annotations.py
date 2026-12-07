"""Bounded public annotation check; never authenticate or infer missing S/U."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://singlecell.broadinstitute.org/single_cell/api/v1'
DEST = ROOT / 'sources/GSE162362/single_cell_portal_annotation_check.json'


def main():
    if DEST.exists():
        print('Frozen portal check already present:', DEST.name)
        return
    session = requests.Session()
    session.trust_env = False
    response = session.get(BASE + '/api_docs', timeout=30)
    response.raise_for_status()
    docs = response.json()
    expected = ['/studies/{id}/file_info', '/studies/{study_id}/study_files',
                '/studies/{accession}/annotations']
    assert all(path in docs['paths'] for path in expected)
    studies = []
    for accession in ['SCP1160', 'SCP1161']:
        record = {'accession': accession, 'responses': []}
        for tail in ['file_info', 'study_files', 'annotations']:
            url = BASE + '/studies/' + accession + '/' + tail
            reply = session.get(url, timeout=30)
            item = {'url': url, 'http_status': reply.status_code}
            if tail == 'annotations' and reply.status_code == 200:
                # Only public categorical annotation fields are stored.
                annotations = reply.json()
                keep = ['name', 'type', 'values', 'scope', 'cluster_name']
                item['annotations'] = [{k: row[k] for k in keep if k in row}
                                       for row in annotations]
                item['response_sha256'] = hashlib.sha256(reply.content).hexdigest()
            record['responses'].append(item)
        studies.append(record)
    receipt = {
        'recorded_utc': datetime.now(timezone.utc).isoformat(),
        'official_documentation_url': BASE,
        'api_documentation_sha256': hashlib.sha256(response.content).hexdigest(),
        'studies': studies,
        'finding': 'Public annotations provide cluster and treatment category; no independent-culture replicate field was returned. File-info endpoints require authentication and were not pursued.',
        'genuine_spliced_unspliced_layers_verified': False,
        'interpretation': 'This check does not prove that additional private/downloadable metadata or S/U files do not exist. No cells or SRA sample numbers were promoted to independent cultures.',
        'model_fits_started': 0,
    }
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'status': 'BOUNDED_PUBLIC_ANNOTATION_CHECK_SAVED',
                      'studies': [r['accession'] for r in studies]}))


if __name__ == '__main__':
    main()
