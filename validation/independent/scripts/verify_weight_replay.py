"""Reload one saved native checkpoint and reproduce its query predictions."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
FAIR = Path("/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison")
sys.path.insert(0, str(FAIR / "code"))
from resource_lease import acquire_cpu_block


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    directory = ROOT / "formal_runs" / f"fold{args.fold}" / f"seed{args.seed}"
    fit = json.loads((directory / "fit.json").read_text())
    lease, lease_file = acquire_cpu_block(8)
    os.environ["JAX_PLATFORM_NAME"] = "cpu"
    import jax.numpy as jnp
    import numpy as np
    from dotmap import DotMap
    from flax.serialization import from_bytes
    from cmonge.models.embedding import BaseEmbedding
    from cmonge.trainers.conditional_monge_trainer import ConditionalMongeTrainer

    kinds = fit["celltype_context"]
    kind_index = {kind: index for index, kind in enumerate(kinds)}

    class Data:
        batch_size = 512
        conditions = kinds

    class ObservedStimulus(BaseEmbedding):
        def __init__(self, datamodule, **kwargs):
            super().__init__(datamodule.batch_size)

        def __call__(self, condition):
            context = jnp.zeros((self.batch_size, len(kinds)))
            return context.at[:, kind_index[condition]].set(1), 1

    ConditionalMongeTrainer.embedding_factory = dict(
        ConditionalMongeTrainer.embedding_factory, observed_identity=ObservedStimulus)
    out = ROOT / "verification"
    out.mkdir(exist_ok=True)
    trainer = ConditionalMongeTrainer(
        jobid=args.seed, logger_path=out / f"replay_{args.fold}_{args.seed}.log.json",
        config=DotMap(fit["configuration"]), datamodule=Data())
    checkpoint = directory / "best_checkpoint.msgpack"
    params = from_bytes(trainer.state_neural_net.params, checkpoint.read_bytes())
    trainer.state_neural_net = trainer.state_neural_net.replace(params=params)
    with np.load(ROOT / "panels" / f"fold{args.fold}" / "query.npz", allow_pickle=False) as payload:
        query = dict(payload)
    with np.load(directory / "predictions.npz", allow_pickle=False) as payload:
        previous = dict(payload)
    if not np.array_equal(query["barcode"], previous["barcode"]):
        raise ValueError("Query barcode mismatch")
    errors, checked = [], 0
    for kind in kinds:
        ids = np.flatnonzero(query["celltype"] == kind)[:8]
        context, contexts = trainer.embedding_module(kind)
        predicted = np.asarray(trainer.transport(jnp.asarray(query["x"][ids]), context[:len(ids)], contexts))
        if not np.allclose(predicted, previous["pred"][ids], rtol=1e-5, atol=1e-6):
            raise ValueError("Saved weights do not reproduce recorded predictions")
        errors.append(float(np.max(np.abs(predicted - previous["pred"][ids]))))
        checked += len(ids)
    record = dict(fold=args.fold, seed=args.seed, passed=True, query_cells_checked=checked,
                  celltypes_checked=len(kinds), max_abs_prediction_difference=max(errors),
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  prediction_sha256=hashlib.sha256((directory / "predictions.npz").read_bytes()).hexdigest(),
                  additional_optimizer_updates=0, test_expression_loaded=False, cpu_resource_lease=lease)
    path = out / f"weight_replay_fold{args.fold}_seed{args.seed}.json"
    path.write_text(json.dumps(record, indent=2))
    print(json.dumps(dict(fold=args.fold, seed=args.seed, passed=True,
                         max_abs_prediction_difference=max(errors))))


if __name__ == "__main__":
    main()
