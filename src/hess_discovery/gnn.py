"""Original deployed graph-local architecture and graph construction."""
import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GATv2Conv, GraphNorm, GlobalAttention
from torch_geometric.data import Data
from torch_geometric.utils import dense_to_sparse
from pymatgen.core import Composition

class DeployedEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs=nn.ModuleList([GATv2Conv(34,4,heads=32,dropout=.2,edge_dim=1,concat=False),
                                  GATv2Conv(4,4,heads=32,dropout=.2,concat=False)])
        self.norms=nn.ModuleList([GraphNorm(4)])
        self.dropout=nn.Dropout(.2);self.activation=nn.ReLU()
        self.gate_nn=nn.Sequential(nn.Linear(4,1),nn.Sigmoid())
        self.att_pool=GlobalAttention(gate_nn=self.gate_nn)
        self.readout_mlp=nn.Sequential(nn.Linear(4,1))

    def forward(self,data):
        out=data.x[:,:-1].float()
        for i in range(len(self.norms)):
            residual=out
            out=self.convs[i](out,data.edge_index,data.edge_attr)
            out=self.norms[i](out,batch=data.batch)
            out=self.dropout(self.activation(out))
            if out.shape==residual.shape:out=out+residual
        return self.readout_mlp(self.att_pool(out,batch=data.batch))

def graph(comp,lookup):
    symbols=[e.symbol for e in Composition(comp).elements]
    assert symbols[-1]=='C'
    x=torch.tensor(np.stack([lookup[e] for e in symbols]),dtype=torch.float32)
    index=dense_to_sparse(torch.ones((len(x),len(x)))-torch.eye(len(x)))[0]
    src,dst=index;carbon=len(x)-1
    attr=torch.zeros(src.size(0),1,dtype=x.dtype)
    mask=src==carbon;attr[mask]=x[dst[mask],-1].unsqueeze(-1)
    mask2=(dst==carbon)&~mask;attr[mask2]=x[src[mask2],-1].unsqueeze(-1)
    mm=~(mask|mask2);attr[mm]=torch.abs(x[src[mm],-1]-x[dst[mm],-1]).unsqueeze(-1)
    return Data(x=x,edge_index=index,edge_attr=attr,batch=torch.zeros(len(x),dtype=torch.long))
