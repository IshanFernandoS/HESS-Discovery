"""HEC5 starting model and graph inputs for the training protocols."""
from pathlib import Path
import re

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv, GraphNorm, GlobalAttention

from hess_discovery.gnn import graph
from hess_discovery.resources import supplementary
ART = supplementary(1) / "release_artifacts"


def element_features():
    table = pd.read_csv(ART / "element_features.csv", index_col="element")
    return {e: v.to_numpy(dtype=np.float32) for e, v in table.iterrows()}, table.columns.tolist()


def canonicalize(comp: str) -> str:
    s = str(comp).strip()
    match = re.match(r"^\s*\(([^)]+)\)\s*C?\s*(\d+)\s*$", s)
    if not match:
        return s
    metals = re.findall(r"[A-Z][a-z]?", match.group(1))
    return f"({''.join(sorted(metals))})C{int(match.group(2))}"


class GCNEncoder(nn.Module):
    def __init__(self, in_channels=35, hidden_dim=4, num_layers=2, heads=32, dropout=0.2):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.convs.append(
            GATv2Conv(
                in_channels=in_channels - 1,
                out_channels=hidden_dim,
                heads=heads,
                dropout=dropout,
                edge_dim=1,
                concat=False,
            )
        )
        for _ in range(1, num_layers):
            self.convs.append(
                GATv2Conv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    heads=heads,
                    dropout=dropout,
                    concat=False,
                )
            )
            self.norms.append(GraphNorm(hidden_dim))
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()
        self.gate_nn = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid())
        self.att_pool = GlobalAttention(gate_nn=self.gate_nn)
        self.readout_mlp = nn.Sequential(nn.Linear(hidden_dim, 1))

    def forward(self, data: Data) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, data.batch
        edge_attr = data.edge_attr if hasattr(data, "edge_attr") else None
        node_features = x[:, :-1].float()
        out = node_features
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            residual = out
            if i == 0:
                out = conv(out, edge_index, edge_attr)
            else:
                out = conv(out, edge_index)
            out = norm(out)
            out = self.activation(out)
            out = self.dropout(out)
            if out.shape == residual.shape:
                out = out + residual
        graph_emb = self.att_pool(out, batch=batch)
        return self.readout_mlp(graph_emb)


def load_model(checkpoint: Path, device: torch.device, in_channels: int = 35) -> GCNEncoder:
    model = GCNEncoder(in_channels=in_channels).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def predict_single_graphs(model: GCNEncoder, graphs: list[Data], device: torch.device) -> np.ndarray:
    preds = []
    model.eval()
    with torch.no_grad():
        for graph in graphs:
            graph = graph.to(device)
            preds.append(float(model(graph).view(-1).detach().cpu().numpy()[0]))
    return np.asarray(preds, dtype=float)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_hec5(hec5_path: str | Path) -> pd.DataFrame:
    hec5 = pd.read_csv(hec5_path)
    if "Composition" not in hec5.columns or "EFA" not in hec5.columns:
        raise ValueError("HEC5 table must contain Composition and EFA columns.")
    hec5 = hec5[["Composition", "EFA"]].copy()
    hec5["Composition"] = hec5["Composition"].astype(str).map(canonicalize)
    hec5["EFA"] = pd.to_numeric(hec5["EFA"], errors="raise")
    return hec5


def load_hec6_unique(hec6_path: str | Path) -> tuple[pd.DataFrame, int]:
    hec6 = pd.read_csv(hec6_path)
    if "Composition" not in hec6.columns or "Actual_EFA" not in hec6.columns:
        raise ValueError("HEC6 table must contain Composition and Actual_EFA columns.")
    hec6 = hec6[["Composition", "Actual_EFA"]].copy()
    hec6["Composition"] = hec6["Composition"].astype(str).map(canonicalize)
    hec6["Actual_EFA"] = pd.to_numeric(hec6["Actual_EFA"], errors="raise")
    duplicate_rows = int(hec6["Composition"].duplicated().sum())
    hec6 = hec6.drop_duplicates("Composition", keep="first").reset_index(drop=True)
    return hec6, duplicate_rows
