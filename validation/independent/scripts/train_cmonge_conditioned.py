"""Fit the preselected native CMonge configuration on one independent fold."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

BASE = Path("/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison")
REPO = Path("/home/gja/最终版_Benchmark_运行环境/models/repos/CMonge/repo")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "code"))
from resource_lease import acquire_cpu_block


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    protocol = json.loads((ROOT / "protocol.json").read_text())
    if args.seed not in protocol["seeds"] or args.fold not in range(3):
        raise ValueError("Unexpected fold or seed")
    out = ROOT / "formal_runs" / f"fold{args.fold}" / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "fit.json").exists():
        raise SystemExit("Completed fit is immutable")
    with (out / "started.json").open("x") as handle:
        json.dump(dict(pid=os.getpid(), started_unix=time.time()), handle)
    lease, lease_file = acquire_cpu_block(8)
    os.environ["JAX_PLATFORM_NAME"] = "cpu"
    os.environ["JAX_COMPILATION_CACHE_DIR"] = str(ROOT / "cache/jax")

    def status(state, **details):
        record = dict(status=state, fold=args.fold, seed=args.seed,
                      pid=os.getpid(), updated_unix=time.time(), **details)
        temporary = out / "status.json.tmp"
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(out / "status.json")

    try:
        status("INITIALIZING", cpu_resource_lease=lease)
        import jax
        import jax.numpy as jnp
        import numpy as np
        import yaml
        from dotmap import DotMap
        from flax.serialization import to_bytes
        from cmonge.models.embedding import BaseEmbedding
        from cmonge.trainers.conditional_monge_trainer import ConditionalMongeTrainer

        panel = ROOT / "panels" / f"fold{args.fold}"
        train = load(panel / "train.npz")
        validation = load(panel / "val.npz")
        query = load(panel / "query.npz")
        for data in (validation, query):
            if not np.array_equal(train["genes"], data["genes"]):
                raise ValueError("Gene axis mismatch")
        donor_sets = [set(data["donor"]) for data in (train, validation, query)]
        if any(donor_sets[i] & donor_sets[j] for i in range(3) for j in range(i)):
            raise ValueError("Donor overlap")
        rng = np.random.default_rng(args.seed)
        batch_size = 512
        kinds = sorted(set(train["celltype"]))
        kind_index = {kind: index for index, kind in enumerate(kinds)}
        sources = {kind: train["x"][(train["label"] == "control") & (train["celltype"] == kind)]
                   for kind in kinds}
        targets = {"train": train, "valid": validation}

        class Pair:
            def __init__(self, kind):
                self.kind = kind

            def get_loaders_by_type(self, split_type):
                def stream(values):
                    while True:
                        ids = rng.choice(len(values), batch_size, replace=len(values) < batch_size)
                        yield jnp.asarray(values[ids])
                data = targets[split_type]
                target = data["x"][(data["label"] == "LMQ") & (data["celltype"] == self.kind)]
                return stream(sources[self.kind]), stream(target)

        class Data:
            def __init__(self):
                self.batch_size = batch_size
                self.conditions = kinds
                self.loaders = {kind: Pair(kind) for kind in kinds}

            def sample_condition(self, split_type):
                return str(rng.choice(kinds))

        class ObservedStimulus(BaseEmbedding):
            def __init__(self, datamodule, **kwargs):
                super().__init__(datamodule.batch_size)

            def __call__(self, condition):
                context = jnp.zeros((self.batch_size, len(kinds)))
                context = context.at[:, kind_index[condition]].set(1)
                return context, 1

        ConditionalMongeTrainer.embedding_factory = dict(
            ConditionalMongeTrainer.embedding_factory, observed_identity=ObservedStimulus)
        official = yaml.safe_load((REPO / "configs/conditional-monge-sciplex.yml").read_text())["model"]
        config = DotMap(dict(
            seed=args.seed, num_train_iters=int(official["num_train_iters"]),
            fitting_loss=official["fitting_loss"], regularizer=official["regularizer"],
            optim=dict(name="adamw", lr=float(official["optim"]["lr"]) * 0.5,
                       kwargs=dict(weight_decay=float(official["optim"]["kwargs"]["weight_decay"]))),
            mlp=dict(dim_hidden=official["mlp"]["dim_hidden"], dim_data=256,
                     dim_cond=len(kinds), dim_cond_map=[32], embed_cond_equal=True,
                     context_entity_bonds=[(0, len(kinds))]),
            embedding=dict(name="observed_identity"),
        ))
        data = Data()
        start = time.monotonic()
        trainer = ConditionalMongeTrainer(jobid=args.seed, logger_path=out / "native_logs.json",
                                          config=config, datamodule=data)
        grads = jax.tree_util.tree_map(jnp.zeros_like, trainer.state_neural_net.params)
        history = []
        best_error = float("inf")
        best_params = None
        validation_seconds = 0.0
        stop_reason = "official10000_iterations"

        def predict(values, kind):
            context, contexts = trainer.embedding_module(kind)
            pieces = []
            for first in range(0, len(values), batch_size):
                block = values[first:first + batch_size]
                pieces.append(np.asarray(trainer.transport(jnp.asarray(block), context[:len(block)], contexts)))
            return np.vstack(pieces).astype(np.float32)

        def validate():
            errors = []
            for unit in sorted(set(validation["unit"])):
                mask = validation["unit"] == unit
                controls = validation["x"][mask & (validation["label"] == "control")]
                truth = validation["x"][mask & (validation["label"] == "LMQ")]
                kind = str(validation["celltype"][mask][0])
                estimated = predict(controls, kind).mean(axis=0, dtype=np.float64)
                errors.append(float(np.mean((estimated - truth.mean(axis=0, dtype=np.float64)) ** 2)))
            return float(np.mean(errors))

        status("TRAINING", cpu_resource_lease=lease, configuration=config.toDict(), step=0)
        for step in range(config.num_train_iters):
            elapsed = time.monotonic() - start
            if elapsed >= protocol["budget_seconds"]:
                stop_reason = "wall_time_budget_reached"
                break
            tick = time.monotonic()
            logging = step % 100 == 0
            batch, _ = trainer.generate_batch(data, "train")
            valid, _ = trainer.generate_batch(data, "valid") if logging else ({"num_contexts": None}, None)
            trainer.key, key = jax.random.split(trainer.key)
            trainer.state_neural_net, grads, logs = trainer.step_fn(
                trainer.state_neural_net, grads=grads, train_batch=batch, dropout_key=key,
                valid_batch=valid, is_logging_step=logging,
                is_gradient_acc_step=(step + 1) % trainer.grad_acc_steps == 0,
                n_train_contexts=batch["num_contexts"], n_valid_contexts=valid["num_contexts"])
            jax.block_until_ready((trainer.state_neural_net, grads, logs))
            with (out / "native_update_clock.jsonl").open("a") as handle:
                handle.write(json.dumps(dict(step=step + 1, start_elapsed=elapsed,
                                             end_elapsed=time.monotonic() - start,
                                             update_seconds=time.monotonic() - tick)) + "\n")
            if logging:
                clean = {str(name): {str(k): float(v) for k, v in values.items()}
                         for name, values in logs.items()}
                if not all(np.isfinite(v) for values in clean.values() for v in values.values()):
                    raise ValueError("Nonfinite native loss")
                history.append(dict(step=step + 1, logs=clean))
                status("TRAINING", step=step + 1, elapsed=time.monotonic() - start,
                       cpu_resource_lease=lease)
            if (step + 1) % 1000 == 0:
                tick = time.monotonic()
                error = validate()
                validation_seconds += time.monotonic() - tick
                history.append(dict(step=step + 1, validation_mse=error))
                if error < best_error:
                    best_error, best_params = error, trainer.state_neural_net.params
                    (out / "best_checkpoint.msgpack").write_bytes(to_bytes(best_params))
        fit_wall = time.monotonic() - start
        actual_steps = int(trainer.state_neural_net.step)
        if actual_steps == 0:
            raise ValueError("No native optimizer updates completed")
        (out / "last_checkpoint.msgpack").write_bytes(to_bytes(trainer.state_neural_net.params))
        tick = time.monotonic()
        error = validate()
        final_validation_seconds = time.monotonic() - tick
        if error < best_error:
            best_error, best_params = error, trainer.state_neural_net.params
            (out / "best_checkpoint.msgpack").write_bytes(to_bytes(best_params))
        trainer.state_neural_net = trainer.state_neural_net.replace(params=best_params)
        tick = time.monotonic()
        predicted = np.empty_like(query["x"])
        for kind in kinds:
            mask = query["celltype"] == kind
            predicted[mask] = predict(query["x"][mask], kind)
        if not np.isfinite(predicted).all():
            raise ValueError("Nonfinite predictions")
        np.savez_compressed(out / "predictions.npz", pred=predicted, genes=train["genes"],
                            barcode=query["barcode"], unit=query["unit"], donor=query["donor"])
        record = dict(fold=args.fold, seed=args.seed, model="CMonge", steps=actual_steps,
                      configuration=config.toDict(), stop_reason=stop_reason, fit_wall_seconds=fit_wall,
                      training_and_initialization_seconds=fit_wall - validation_seconds,
                      periodic_validation_seconds=validation_seconds,
                      final_validation_seconds=final_validation_seconds,
                      prediction_and_save_seconds=time.monotonic() - tick,
                      best_validation_mse=best_error, cpu_resource_lease=lease,
                      source_sha256=digest(REPO / "cmonge/trainers/conditional_monge_trainer.py"),
                      adapter_sha256=digest(Path(__file__)), protocol_sha256=digest(ROOT / "protocol.json"),
                      prediction_sha256=digest(out / "predictions.npz"), test_expression_loaded=False,
                      pretrained_weights_used=False, celltype_context=kinds, history=history)
        (out / "fit.json").write_text(json.dumps(record, indent=2))
        status("PREDICTION_COMPLETE", steps=actual_steps, best_validation_mse=best_error)
    except Exception:
        status("FAILED", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
