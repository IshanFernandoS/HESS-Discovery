"""Original cached-attention dropout operations; seeds and full-pool scope are external inputs."""
import torch

def prepare(batch,model):
    conv=model.convs[0];model.eval()
    with torch.no_grad():
        _,(edge,alpha)=conv(batch.x[:,:-1],batch.edge_index,batch.edge_attr,return_attention_weights=True)
        source=conv.lin_l(batch.x[:,:-1]).view(-1,32,4)[edge[0]]
    return batch,edge[1],alpha,source

def draw(model,cache,training=True):
    batch,dst,alpha,source=cache;conv=model.convs[0]
    weights=torch.nn.functional.dropout(alpha,p=conv.dropout,training=training)
    messages=source*weights.unsqueeze(-1)
    full=torch.zeros((batch.x.size(0),32,4),dtype=source.dtype)
    full.index_add_(0,dst,messages)
    out=full.mean(1)+conv.bias
    out=model.norms[0](out,batch=batch.batch)
    out=torch.nn.functional.dropout(model.activation(out),p=.2,training=training)
    return model.readout_mlp(model.att_pool(out,batch=batch.batch)).view(-1)
