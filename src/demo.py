import argparse,json
from pathlib import Path
import torch
from torchvision import datasets,transforms
from data import CLASSES
p=argparse.ArgumentParser();p.add_argument('--out',default='resultados');p.add_argument('--model',default='INT8');p.add_argument('--data',default='data');a=p.parse_args();o=Path(a.out);meta=json.loads((o/'metadata.json').read_text());assert meta['dataset']=='CIFAR-10','Execute o experimento real primeiro';torch.backends.quantized.engine=meta['backend'];torch.set_num_threads(meta['threads']);m=torch.jit.load(str(o/'modelos'/f'{a.model}_jit.pt')).eval();ds=datasets.CIFAR10(a.data,train=False,download=True,transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize((.4914,.4822,.4465),(.2470,.2435,.2616))]));
with torch.inference_mode():
    for i in range(10):
        x,y=ds[i];pred=int(m(x.unsqueeze(0)).argmax(1));print(f'{i:02d} | real: {CLASSES[y]} | previsto: {CLASSES[pred]}')
