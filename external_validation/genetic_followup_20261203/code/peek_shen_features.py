"""Inspect only gene/construct names from cached original archive prefix; never train on partial RNA."""
import gzip,io,json,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    prefix=ROOT/'raw/Shen2026/GSM8442771_B1_1_filtered_feature_bc_matrix.tar.gz.segments/00000.bin'
    assert prefix.exists()
    with tarfile.open(fileobj=io.BytesIO(prefix.read_bytes()),mode='r|gz') as archive:
        for member in archive:
            print(json.dumps(dict(member=member.name,bytes=member.size)),flush=True)
            if 'features' in member.name:
                content=archive.extractfile(member).read()
                if member.name.endswith('.gz'):content=gzip.decompress(content)
                lines=content.decode().splitlines()
                record=dict(status='FEATURE_NAMES_FROM_ARCHIVE_PREFIX_ONLY',genes=len(lines),examples=lines[:4],
                            constructs=[x for x in lines if not x.startswith('ENSMUSG')],RNA_matrix_complete=False)
                (ROOT/'sources/shen_feature_names.json').write_text(json.dumps(record,indent=2))
                print(json.dumps(record),flush=True);return
    raise RuntimeError('No feature metadata in cached prefix; wait for full original archive')

if __name__=='__main__':main()
