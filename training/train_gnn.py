"""Optional HEC5 training of the starting GNN."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

from hess_discovery.gnn import graph
from hess_discovery.resources import supplementary
ROOT = supplementary(1)
ART = ROOT / "release_artifacts"
from graphs import GCNEncoder, set_seed, element_features as load_element_features, load_hec5


def attach_targets(graphs: list, targets: np.ndarray) -> list:
    for graph, target in zip(graphs, targets):
        graph.y = torch.tensor(float(target), dtype=torch.float32)
    return graphs

def make_graphs(compositions: list[str], element_features: dict[str, np.ndarray]) -> list:
    return [graph(comp, element_features) for comp in compositions]

def predict_loader(model: nn.Module, graphs: list, device: torch.device, batch_size: int) -> np.ndarray:
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    pred = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred.append(model(batch).view(-1).detach().cpu().numpy())
    return np.concatenate(pred)

def train_checkpoint(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    element_features, feature_labels = load_element_features()

    hec5 = load_hec5(args.hec5)
    indices = np.arange(len(hec5))
    train_idx, holdout_idx = train_test_split(
        indices,
        test_size=args.holdout_fraction,
        random_state=args.split_seed,
    )
    train = hec5.iloc[train_idx].reset_index(drop=True)
    holdout = hec5.iloc[holdout_idx].reset_index(drop=True)
    train_graphs = attach_targets(
        make_graphs(train["Composition"].tolist(), element_features),
        train["EFA"].to_numpy(dtype=float),
    )
    holdout_graphs = attach_targets(
        make_graphs(holdout["Composition"].tolist(), element_features),
        holdout["EFA"].to_numpy(dtype=float),
    )

    model = GCNEncoder(in_channels=len(feature_labels)).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        amsgrad=False,
    )
    loss_fn = nn.SmoothL1Loss()
    train_loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=True)

    best_state = None
    best_r2 = -np.inf
    stale = 0
    history = []
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        total_loss = 0.0
        n_graphs = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            pred = model(batch).view(-1)
            loss = loss_fn(pred, batch.y.view(-1))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * batch.num_graphs
            n_graphs += batch.num_graphs

        if epoch % args.eval_every != 0:
            continue

        holdout_pred = predict_loader(model, holdout_graphs, device, args.batch_size)
        holdout_r2 = float(r2_score(holdout["EFA"].to_numpy(dtype=float), holdout_pred))
        row = {
            "epoch": int(epoch),
            "train_loss": total_loss / max(1, n_graphs),
            "holdout_r2": holdout_r2,
            "holdout_mae": float(mean_absolute_error(holdout["EFA"], holdout_pred)),
        }
        history.append(row)
        print(row)

        if holdout_r2 > best_r2:
            best_r2 = holdout_r2
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if args.patience and stale >= args.patience:
            break

    if best_state is None:
        raise RuntimeError("Training ended before the first hold-out evaluation.")
    output_checkpoint = Path(args.output_checkpoint) if args.output_checkpoint else outdir / "gnn.pth"
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, output_checkpoint)
    pd.DataFrame(history).to_csv(outdir / "training_history.csv", index=False)
    print(f"Saved best checkpoint to {output_checkpoint.resolve()} with hold-out R2={best_r2:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run HEC GNN training and evaluation.")
    parser.add_argument("--hec5", default=ART / "HEC5_training_targets.csv")
    parser.add_argument("--outdir", default=ROOT / "reproduced_training/starting_model")
    parser.add_argument("--holdout-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--max-epochs", type=int, default=1_000_000)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--output-checkpoint", default=None)
    train_checkpoint(parser.parse_args())
