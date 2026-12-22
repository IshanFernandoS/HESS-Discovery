# Record of the code used for this step. It imports modules from the original
# project workspace (e.g. validations.*) that are not part of this deposit, so it
# does not run here. Use the verification scripts for reproduction.
"""HEC5-only fine-tuning of the EFA GNN, with the checkpoint selected on HEC6 MAE.

GraphNorm receives graph IDs. The 'graph_local' variant (selected) keeps the
single executed GATv2 convolution; 'two_layer' executes both. Settings are
recorded in release_artifacts/gnn_training_protocol.json and the selection in
release_artifacts/gnn_checkpoint_selection.json.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

from Model_Building import load_hec5, load_hec6_unique, set_seed
from validations.generate_refined_figure_s10 import (
    GCNEncoder, build_matminer_element_feature_lookup,
    graph_from_composition_matminer, load_model, predict_single_graphs,
)

DEFAULT_OUT = Path("validation_outputs/efa_finetune_hec5_hec6_v1")


class FineTuneEncoder(GCNEncoder):
    """Keep all registered modules; fix graph normalization and optionally layer traversal."""
    def __init__(self, variant="graph_local"):
        super().__init__()
        if variant not in {"graph_local", "two_layer"}:
            raise ValueError(variant)
        self.variant = variant

    def forward(self, data):
        out, batch = data.x[:, :-1].float(), data.batch
        layers = len(self.norms) if self.variant == "graph_local" else len(self.convs)
        for i in range(layers):
            residual = out
            out = self.convs[i](out, data.edge_index, data.edge_attr) if i == 0 else self.convs[i](out, data.edge_index)
            if self.variant == "graph_local":
                out = self.norms[i](out, batch=batch)
            elif i > 0:
                out = self.norms[i-1](out, batch=batch)
            out = self.dropout(self.activation(out))
            if out.shape == residual.shape:
                out = out + residual
        return self.readout_mlp(self.att_pool(out, batch=batch))


def load_finetuned_checkpoint(outdir):
    outdir = Path(outdir)
    info = json.loads((outdir / "run_summary.json").read_text())
    model = FineTuneEncoder(info["selected_variant"])
    model.load_state_dict(torch.load(outdir / "finetuned_checkpoint.pth", map_location="cpu", weights_only=True))
    return model.eval()


def load_selected_checkpoint(outdir=DEFAULT_OUT):
    outdir = Path(outdir)
    info = json.loads((outdir / "selected_model.json").read_text())
    model = FineTuneEncoder(info["variant"])
    model.load_state_dict(torch.load(outdir / "selected_checkpoint.pth", map_location="cpu", weights_only=True))
    return model.eval()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def regression_metrics(actual, predicted):
    return {
        "n": len(actual),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
        "bias": float(np.mean(predicted - actual)),
    }


def predict(model, graphs):
    if not isinstance(model, FineTuneEncoder):
        return predict_single_graphs(model, graphs, torch.device("cpu"))
    model.eval()
    outputs = []
    with torch.no_grad():
        for batch in DataLoader(graphs, batch_size=64, shuffle=False):
            outputs.extend(model(batch).view(-1).tolist())
    return np.asarray(outputs)


def state_copy(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def signature(state):
    return {k: list(v.shape) for k, v in state.items()}


def candidate_allowed(metrics, baseline_mae, tolerance):
    return bool(np.isfinite(metrics["hec6_mae"])
                and metrics["hec5_holdout_mae"] <= baseline_mae * tolerance)


def check_model(model, graphs, single_predictions):
    calls = []
    handles = [conv.register_forward_hook(lambda module, args, output, i=i: calls.append(i))
               for i, conv in enumerate(model.convs)]
    predict(model, graphs[:1])
    for handle in handles:
        handle.remove()
    batched = []
    with torch.no_grad():
        for batch in DataLoader(graphs, batch_size=256, shuffle=False):
            batched.extend(model(batch).view(-1).tolist())
    delta = np.asarray(batched) - single_predictions
    return {
        "declared_convolutions": len(model.convs),
        "normalization_modules": len(model.norms),
        "executed_convolution_indices": calls,
        "original_forward_code_unchanged": True,
        "batched_vs_single_max_abs_difference": float(np.max(np.abs(delta))),
        "batched_vs_single_mean_abs_difference": float(np.mean(np.abs(delta))),
        "normalization_note": "The starting forward pass calls GraphNorm without graph batch IDs. "
                              "Baseline uses one graph per call; repair variants pass graph IDs explicitly.",
        "layer_note": "Existing zip(convs, norms) executes only min(lengths) convolutions. "
                      "The graph_local variant preserves that execution; two_layer activates both declared layers.",
    }, np.asarray(batched)


def write_predictions(outdir, name, frame, actual_column, old, new):
    output = frame.copy()
    output["Frozen_EFA"] = old
    output["Finetuned_EFA"] = new
    output["Frozen_residual"] = old - output[actual_column]
    output["Finetuned_residual"] = new - output[actual_column]
    output.to_csv(outdir / f"{name}_predictions.csv", index=False)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_gnn_model_4_2_32_88.0.pth"))
    parser.add_argument("--hec5", type=Path, default=Path("data/HEC5_output.csv"))
    parser.add_argument("--hec6", type=Path, default=Path("DFT_Calculations/DFT_calculated_EFA_for_HEC6.csv"))
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[5e-5, 2e-4, 1e-3])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--variant", choices=["graph_local", "two_layer"], default="graph_local")
    parser.add_argument("--hec5-mae-tolerance", type=float, default=1.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1 or args.eval_every < 1:
        raise ValueError("Epochs, evaluation interval and batch size must be positive.")
    args.outdir.mkdir(parents=True, exist_ok=True)
    if (args.outdir / "finetuned_checkpoint.pth").exists() and not args.check_only:
        raise FileExistsError("Use a fresh output directory; a completed run already exists.")
    torch.set_num_threads(1)
    set_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    start = time.time()
    checkpoint_hash = digest(args.checkpoint)
    protocol = {
        "training": "Original HEC5 90% split only; numeric DFT-EFA targets; SmoothL1(beta=1).",
        "hec5_holdout": "Original 10% checkpoint-selection subset; no weight updates.",
        "hec6_role": "Validation for early stopping and learning-rate/checkpoint selection.",
        "selection": "Lowest HEC6 validation MAE among checkpoints with HEC5 holdout MAE <= "
                     f"{args.hec5_mae_tolerance} times baseline. Baseline itself is eligible.",
        "unchanged": "Same registered modules, dimensions, head count, dropout, graph construction and 35 features.",
        "variant": args.variant,
        "forward_repairs": "GraphNorm receives graph IDs. two_layer additionally executes both declared convolutions "
                           "with the existing hidden GraphNorm after the second convolution. graph_local preserves "
                           "the old single executed convolution.",
        "optimizer": "Adam, weight_decay=1e-6, fresh optimizer state; gradient clipping norm=5.",
        "forward_batch_size": args.batch_size,
        "learning_rates": args.learning_rates, "max_epochs_per_rate": args.epochs,
        "eval_every_epochs": args.eval_every, "patience_evaluations": args.patience,
        "seed": args.seed, "split_seed": 42, "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": checkpoint_hash, "hec5_sha256": digest(args.hec5),
        "hec6_sha256": digest(args.hec6),
        "forward_source_sha256": hashlib.sha256(inspect.getsource(GCNEncoder).encode()).hexdigest(),
        "repaired_source_sha256": hashlib.sha256(inspect.getsource(FineTuneEncoder).encode()).hexdigest(),
    }
    (args.outdir / "protocol.json").write_text(json.dumps(protocol, indent=2))
    features, labels = build_matminer_element_feature_lookup(Path("."))
    hec5 = load_hec5(args.hec5)
    hec6, duplicates = load_hec6_unique(args.hec6)
    assert hec5.Composition.is_unique and hec6.Composition.is_unique
    assert set(hec5.Composition).isdisjoint(hec6.Composition)
    assert len(hec6) == 22
    train_idx, holdout_idx = train_test_split(np.arange(len(hec5)), test_size=.1, random_state=42)
    train = hec5.iloc[train_idx].reset_index(drop=True)
    holdout = hec5.iloc[holdout_idx].reset_index(drop=True)
    split = hec5.copy()
    split["split"] = "HEC5 training"
    split.loc[holdout_idx, "split"] = "HEC5 holdout guard"
    split.to_csv(args.outdir / "hec5_split.csv", index=False)
    hec6.to_csv(args.outdir / "hec6_validation_targets.csv", index=False)
    pd.DataFrame.from_dict(features, orient="index", columns=labels).to_csv(args.outdir / "element_features.csv", index_label="element")
    graphs = {}
    for name, frame in [("train", train), ("holdout", holdout), ("hec6", hec6)]:
        graphs[name] = [graph_from_composition_matminer(c, features) for c in frame.Composition]
        assert all(torch.isfinite(g.x[:, :-1]).all() and torch.isfinite(g.edge_attr).all() for g in graphs[name])
    actual = {"train": train.EFA.to_numpy(), "holdout": holdout.EFA.to_numpy(),
              "hec6": hec6.Actual_EFA.to_numpy()}
    model = load_model(args.checkpoint, torch.device("cpu"))
    original = state_copy(model)
    frozen = {name: predict(model, gs) for name, gs in graphs.items()}
    baseline = {name: regression_metrics(actual[name], frozen[name]) for name in graphs}
    check, batched = check_model(model, graphs["holdout"], frozen["holdout"])
    check.update(batched_hec5_holdout_metrics=regression_metrics(actual["holdout"], batched),
                 single_graph_baseline_metrics=baseline, duplicate_hec6_rows_removed=duplicates,
                 feature_count=len(labels), architecture_state_shapes=signature(original))
    (args.outdir / "inference_check.json").write_text(json.dumps(check, indent=2))
    print("BASELINE", json.dumps(baseline), flush=True)
    print("CHECK", json.dumps({k: v for k, v in check.items() if k not in ["architecture_state_shapes", "single_graph_baseline_metrics"]}), flush=True)
    if args.check_only:
        return
    model = FineTuneEncoder(args.variant)
    model.load_state_dict(original, strict=True)
    before_training = {name: regression_metrics(actual[name], predict(model, gs)) for name, gs in graphs.items()}
    (args.outdir / "repaired_before_training_metrics.json").write_text(json.dumps(before_training, indent=2))
    model.eval()
    one_at_a_time = predict_single_graphs(model, graphs["holdout"], torch.device("cpu"))
    batched = predict(model, graphs["holdout"])
    np.testing.assert_allclose(one_at_a_time, batched, atol=1e-3, rtol=1e-5)
    check["repaired_batch_max_abs_difference"] = float(np.max(np.abs(one_at_a_time-batched)))
    (args.outdir / "inference_check.json").write_text(json.dumps(check, indent=2))
    print("REPAIRED_INITIAL", json.dumps(before_training), flush=True)
    for g, target in zip(graphs["train"], actual["train"]):
        g.y = torch.tensor([target], dtype=torch.float32)
    best_state, best_mae = copy.deepcopy(original), baseline["hec6"]["mae"]
    best_info = {"run": "frozen_baseline", "epoch": 0, "learning_rate": None}
    history, runs = [], []
    for lr in args.learning_rates:
        set_seed(args.seed)
        model.load_state_dict(original, strict=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)
        loader = DataLoader(graphs["train"], batch_size=args.batch_size, shuffle=True)
        run_id = f"lr_{lr:g}"
        local_best, stale = baseline["hec6"]["mae"], 0
        loss_fn = torch.nn.SmoothL1Loss()
        run_start = time.time()
        for epoch in range(1, args.epochs+1):
            model.train()
            total_loss = 0.
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                prediction = model(batch).view(-1)
                loss = loss_fn(prediction, batch.y.view(-1))
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss: {run_id}, epoch {epoch}")
                loss.backward()
                total_loss += float(loss.detach()) * batch.num_graphs
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
            if epoch % args.eval_every and epoch != args.epochs:
                continue
            h5, h6 = predict(model, graphs["holdout"]), predict(model, graphs["hec6"])
            row = {"run": run_id, "learning_rate": lr, "epoch": epoch,
                   "train_smooth_l1": total_loss/len(train),
                   "hec5_holdout_mae": float(mean_absolute_error(actual["holdout"], h5)),
                   "hec5_holdout_r2": float(r2_score(actual["holdout"], h5)),
                   "hec6_mae": float(mean_absolute_error(actual["hec6"], h6)),
                   "hec6_r2": float(r2_score(actual["hec6"], h6)),
                   "elapsed_seconds": time.time()-start}
            allowed = candidate_allowed(row, baseline["holdout"]["mae"], args.hec5_mae_tolerance)
            row["passes_hec5_guard"] = allowed
            if allowed and row["hec6_mae"] < best_mae:
                best_mae = row["hec6_mae"]
                best_state = state_copy(model)
                best_info = {"run": run_id, "epoch": epoch, "learning_rate": lr}
                torch.save(best_state, args.outdir / "best_so_far.pth")
                (args.outdir / "best_so_far.json").write_text(json.dumps({**best_info, **row}, indent=2))
            if allowed and row["hec6_mae"] < local_best:
                local_best, stale = row["hec6_mae"], 0
            else:
                stale += 1
            history.append(row)
            pd.DataFrame(history).to_csv(args.outdir / "training_history.csv", index=False)
            print(json.dumps(row), flush=True)
            if stale >= args.patience:
                break
        torch.save(state_copy(model), args.outdir / f"{run_id}_last.pth")
        runs.append({"run": run_id, "last_epoch": epoch, "best_eligible_hec6_mae": local_best,
                     "elapsed_seconds": time.time()-run_start})
    selected_variant = args.variant if best_info["epoch"] else "graph_local"
    model = FineTuneEncoder(selected_variant)
    model.load_state_dict(best_state, strict=True)
    assert signature(best_state) == signature(original)
    assert digest(args.checkpoint) == checkpoint_hash
    torch.save(best_state, args.outdir / "finetuned_checkpoint.pth")
    final = {name: predict(model, gs) for name, gs in graphs.items()}
    results = []
    for name, frame, target in [("train", train, "EFA"), ("holdout", holdout, "EFA"), ("hec6", hec6, "Actual_EFA")]:
        write_predictions(args.outdir, name, frame, target, frozen[name], final[name])
        for label, pred in [("frozen_single_graph", frozen[name]), ("selected_finetuned", final[name])]:
            results.append({"subset": name, "checkpoint": label, **regression_metrics(actual[name], pred)})
    result_frame = pd.DataFrame(results)
    result_frame.to_csv(args.outdir / "regression_metrics.csv", index=False)
    summary = {"selected": best_info, "selected_variant": selected_variant,
               "selected_sha256": digest(args.outdir / "finetuned_checkpoint.pth"),
               "original_checkpoint_unchanged": True, "architecture_state_shapes_unchanged": True,
               "changed_state_tensors": [k for k in original if not torch.equal(original[k], best_state[k])],
               "runs": runs, "elapsed_seconds": time.time()-start,
               "validation_not_independent_test": True,
               "literature_used_for_selection": False}
    (args.outdir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, name in zip(axes, ["holdout", "hec6"]):
        ax.scatter(actual[name], frozen[name], s=20, color="#777777", label="Frozen")
        ax.scatter(actual[name], final[name], s=20, color="#218577", label="Fine-tuned")
        lo = min(actual[name].min(), frozen[name].min(), final[name].min())
        hi = max(actual[name].max(), frozen[name].max(), final[name].max())
        ax.plot([lo, hi], [lo, hi], "--", color="#444444", lw=1)
        ax.set_xlabel("DFT-EFA")
        ax.set_ylabel("Predicted EFA")
        ax.set_title("HEC5 holdout guard" if name == "holdout" else "HEC6 selection validation")
        ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(args.outdir / f"regression_comparison.{ext}", dpi=200)
    plt.close(fig)
    print("SELECTED", json.dumps(summary), flush=True)
    print(result_frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
