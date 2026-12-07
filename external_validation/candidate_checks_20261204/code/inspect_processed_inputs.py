"""Inspect actual file schemas, biological identifiers and native input availability."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def inspect_tcf4():
    source = ROOT / 'sources/GSE147247/counts.tar'
    rows = []
    with tarfile.open(source) as archive:
        for member in archive.getmembers():
            with gzip.open(archive.extractfile(member), 'rt', encoding='utf-8') as stream:
                header = next(csv.reader([stream.readline()]))
                features, n_probe, fractional, tcf = [], 0, 0, None
                for i, line in enumerate(stream):
                    gene, values = line.rstrip().split(',', 1)
                    gene = gene.strip('"')
                    features.append(gene)
                    if i < 100 or gene == 'Tcf4':
                        vector = np.fromstring(values, sep=',')
                        assert len(vector) == len(header) - 1
                        if i < 100:
                            n_probe += len(vector)
                            fractional += int(np.count_nonzero(np.abs(vector - np.rint(vector)) > 1e-6))
                        if gene == 'Tcf4':
                            tcf = dict(present=True, detected_cells=int(np.count_nonzero(vector)),
                                       measured_cells=len(vector), mean_source_value=float(vector.mean()))
                rows.append(dict(file=member.name, cells=len(header)-1, features=len(features),
                                 fractional_values_in_first_100_genes=fractional,
                                 probed_values=n_probe, Tcf4=tcf or dict(present=False),
                                 ready_spliced_unspliced_layers=False,
                                 source_not_integer_UMI_counts=fractional>0,
                                 header_has_sample_prefix=all('_' in c for c in header[1:])))
                (ROOT / 'sources/GSE147247' / (member.name.split('_Seurat')[0] + '_genes.json')).write_text(json.dumps(features), encoding='utf-8')
    result = dict(accession='GSE147247', archive_sha256=hashlib.file_digest(source.open('rb'), 'sha256').hexdigest(),
                  samples=rows, unit_scope='Sample-specific embryonic cortex libraries; litter/embryo-pool map not supplied in processed files',
                  no_integer_rounding_or_inverse_normalization=True, model_training_started=False)
    (ROOT / 'sources/GSE147247/processed_input_check.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return dict(dataset='GSE147247', samples=len(rows), cells=sum(r['cells'] for r in rows),
                WT_with_Tcf4=[r['file'] for r in rows if '_WT_' in r['file'] and r['Tcf4']['present']],
                all_matrices_contain_fractional_values=all(r['source_not_integer_UMI_counts'] for r in rows))


def inspect_islet_archive():
    with tarfile.open(ROOT / 'sources/GSE142465/processed.tar') as archive:
        members=[dict(name=m.name, bytes=m.size) for m in archive.getmembers()]
    result=dict(accession='GSE142465', archive_members=members,
                small_H5_is_reference_spikein_only=all('GSM4228200_' in m['name'] for m in members),
                islet_raw_counts_in_this_archive=False,
                interpretation='Corrected TPM matrices exist separately; this small archive does not provide islet UMI counts',
                model_training_started=False)
    (ROOT / 'sources/GSE142465/processed_input_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    for result in [inspect_tcf4(), inspect_islet_archive()]:
        print(json.dumps(result),flush=True)
