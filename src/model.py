import copy
import torch
from torch import nn
from torch.nn.utils import prune
from torch.ao import quantization as aq

class CNN(nn.Module):
    def __init__(self,widths=(32,64,128)):
        super().__init__(); self.widths=tuple(widths)
        self.quant=aq.QuantStub()
        self.blocks=nn.ModuleList([nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.MaxPool2d(2)) for a,b in zip((3,*widths[:-1]),widths)])
        self.fc=nn.Linear(widths[-1]*16,10); self.dequant=aq.DeQuantStub()
    def forward(self,x):
        x=self.quant(x)
        for block in self.blocks: x=block(x)
        return self.dequant(self.fc(torch.flatten(x,1)))
    def fuse(self):
        self.eval()
        for block in self.blocks: aq.fuse_modules(block,['0','1','2'],inplace=True)
        return self

def unstructured(base,ratio):
    m=copy.deepcopy(base).cpu().eval()
    layers=[(l,'weight') for l in m.modules() if isinstance(l,(nn.Conv2d,nn.Linear))]
    prune.global_unstructured(layers,pruning_method=prune.L1Unstructured,amount=ratio)
    for l,n in layers: prune.remove(l,n)
    return m

@torch.no_grad()
def structured(base,ratio):
    base=copy.deepcopy(base).cpu().eval(); widths=tuple(max(1,round(w*(1-ratio))) for w in base.widths)
    m=CNN(widths).eval(); prev=torch.arange(3)
    for old,new,k in zip(base.blocks,m.blocks,widths):
        idx=old[0].weight.abs().sum((1,2,3)).topk(k).indices.sort().values
        new[0].weight.copy_(old[0].weight[idx][:,prev])
        for n in ('weight','bias','running_mean','running_var'): getattr(new[1],n).copy_(getattr(old[1],n)[idx])
        new[1].num_batches_tracked.copy_(old[1].num_batches_tracked); prev=idx
    m.fc.weight.copy_(base.fc.weight.reshape(10,base.widths[-1],16)[:,prev].reshape(10,-1));m.fc.bias.copy_(base.fc.bias)
    return m

@torch.no_grad()
def static_int8(base,loader,backend):
    torch.backends.quantized.engine=backend
    m=copy.deepcopy(base).cpu().fuse();m.qconfig=aq.get_default_qconfig(backend);aq.prepare(m,inplace=True)
    for i,(x,_) in enumerate(loader):
        if i>=20:break
        m(x)
    aq.convert(m,inplace=True);return m.eval()

def macs(w):return sum((32//2**i)**2*a*b*9 for i,(a,b) in enumerate(zip((3,*w[:-1]),w)))+w[-1]*16*10

def tensor_bytes(o):
    if isinstance(o,torch.Tensor):
        n=o.numel()*o.element_size()
        if o.is_quantized and o.qscheme() in (torch.per_channel_affine,torch.per_channel_symmetric,torch.per_channel_affine_float_qparams):n+=tensor_bytes(o.q_per_channel_scales())+tensor_bytes(o.q_per_channel_zero_points())
        return n
    if isinstance(o,dict):return sum(tensor_bytes(v) for v in o.values())
    if isinstance(o,(tuple,list)):return sum(tensor_bytes(v) for v in o)
    return 0
