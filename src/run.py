import argparse,copy,csv,json,platform,random,time,statistics,sys
from pathlib import Path
import numpy as np,torch
from torch import nn
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from model import CNN,unstructured,structured,static_int8,macs,tensor_bytes
from data import loaders
@torch.inference_mode()
def predict(m,loader,device):
    m.eval();ys=[];ps=[];total=0
    for x,y in loader:
        z=m(x.to(device));total+=nn.functional.cross_entropy(z,y.to(device),reduction='sum').item();ys.extend(y.tolist());ps.extend(z.argmax(1).cpu().tolist())
    return total/len(ys),np.array(ys),np.array(ps)
def train(m,tr,val,device,epochs,lr,tag,history):
    m.to(device);opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=1e-4)
    best,_,_=predict(m,val,device);state=copy.deepcopy(m.state_dict())
    for ep in range(1,epochs+1):
        m.train();loss=0;n=0
        for x,y in tr:
            x,y=x.to(device),y.to(device);opt.zero_grad(set_to_none=True);l=nn.functional.cross_entropy(m(x),y);l.backward();opt.step();loss+=l.item()*len(y);n+=len(y)
        vl,ys,ps=predict(m,val,device);acc=accuracy_score(ys,ps);history.append(dict(modelo=tag,epoca=ep,loss_treino=loss/n,loss_val=vl,acc_val=acc))
        if vl<best:best=vl;state=copy.deepcopy(m.state_dict())
        print(f'{tag} {ep}/{epochs}: loss_val={vl:.4f} acc_val={acc:.4f}',flush=True)
    m.load_state_dict(state);return m.cpu().eval()
@torch.inference_mode()
def benchmark(m,x,repeats):
    def measure(inp,loops):
        for _ in range(10):m(inp)
        times=[]
        for _ in range(loops):
            t=time.perf_counter_ns();m(inp);times.append((time.perf_counter_ns()-t)/1e6)
        return statistics.median(times),float(np.percentile(times,95))
    p50,p95=measure(x[:1],repeats);batch50,_=measure(x[:64],max(10,repeats//5));return p50,p95,len(x[:64])*1000/batch50
def save_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--out',default='resultados');p.add_argument('--epochs',type=int,default=25);p.add_argument('--ft-epochs',type=int,default=5);p.add_argument('--seed',type=int,default=3606);p.add_argument('--batch',type=int,default=128);p.add_argument('--workers',type=int,default=2);p.add_argument('--threads',type=int,default=1);p.add_argument('--repeats',type=int,default=100);p.add_argument('--smoke',action='store_true');p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');a=p.parse_args()
    if a.smoke:a.epochs=a.ft_epochs=1;a.workers=0;a.batch=64;a.repeats=10
    if min(a.epochs,a.ft_epochs,a.threads,a.repeats,a.batch)<1:p.error('Parâmetros devem ser positivos')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);(out/'modelos').mkdir(exist_ok=True)
    for n in ['metadata.json','metricas.csv','historico.csv','confusoes.json']:(out/n).unlink(missing_ok=True)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.set_num_threads(a.threads)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    dev=torch.device('cuda' if not a.smoke and (a.device=='cuda' or a.device=='auto' and torch.cuda.is_available()) else 'cpu')
    tr,val,te,cal=loaders(a);history=[];baseline=train(CNN(),tr,val,dev,a.epochs,.001,'FP32',history)
    torch.save(baseline.state_dict(),out/'baseline_treinado.pt');variants=[('FP32','original',0,False,baseline)]
    for r in (.25,.5,.75):
        variants.append((f'U{int(r*100)}','nao_estruturado',r,False,unstructured(baseline,r)));s=structured(baseline,r);variants.append((f'E{int(r*100)}','estruturado',r,False,s));ft=train(copy.deepcopy(s),tr,val,dev,a.ft_epochs,.0003,f'E{int(r*100)}FT',history);variants.append((f'E{int(r*100)}FT','estruturado',r,True,ft))
    backend=next((b for b in ('x86','fbgemm','qnnpack') if b in torch.backends.quantized.supported_engines),None)
    if backend is None:raise RuntimeError('Backend INT8 indisponível')
    variants.append(('INT8','quantizacao',0,False,static_int8(baseline,cal,backend)))
    x=next(iter(te))[0];x=x.repeat((64+len(x)-1)//len(x),1,1,1)[:64]
    rows=[];conf={}
    for name,kind,r,ft,m in variants:
        m=m.cpu().eval();w=m.widths
        if name!='INT8':m=copy.deepcopy(m).fuse()
        _,ys,ps=predict(m,te,'cpu');p50,p95,t=benchmark(m,x,a.repeats);state=m.state_dict();path=out/'modelos'/f'{name}.pt';torch.save(state,path)
        traced=torch.jit.trace(m,x[:1]);traced.save(str(out/'modelos'/f'{name}_jit.pt'));loaded=torch.jit.load(str(out/'modelos'/f'{name}_jit.pt')).eval()
        with torch.inference_mode():torch.testing.assert_close(loaded(x[:1]),m(x[:1]))
        params=sum(a0*b0*9+b0 for a0,b0 in zip((3,*w[:-1]),w))+w[-1]*16*10
        rows.append(dict(modelo=name,tipo=kind,poda=r,finetuning=ft,acuracia=accuracy_score(ys,ps),f1_macro=f1_score(ys,ps,average='macro',labels=list(range(10)),zero_division=0),tamanho_kib=path.stat().st_size/1024,tensores_kib=tensor_bytes(state)/1024,latencia_ms=p50,p95_ms=p95,throughput_img_s=t,parametros=params,macs=macs(w)));conf[name]=confusion_matrix(ys,ps,labels=list(range(10))).tolist();print(rows[-1],flush=True)
    save_csv(out/'metricas.csv',rows);save_csv(out/'historico.csv',history);(out/'confusoes.json').write_text(json.dumps(conf),encoding='utf-8')
    cpu=platform.processor() or platform.machine()
    if Path('/proc/cpuinfo').exists():cpu=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),cpu)
    meta=dict(dataset='SINTETICO_SMOKE' if a.smoke else 'CIFAR-10',seed=a.seed,epochs=a.epochs,ft_epochs=a.ft_epochs,batch=a.batch,threads=a.threads,repeats=a.repeats,train_device=str(dev),gpu=torch.cuda.get_device_name(0) if dev.type=='cuda' else None,cpu=cpu,platform=platform.platform(),torch=torch.__version__,backend=backend,split=[len(d.dataset) for d in (tr,val,te,cal)],python=sys.version.split()[0])
    (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8');print('Concluído:',out,flush=True)
if __name__=='__main__':main()
