"""Figuras complementares a partir dos arquivos originais da execução."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
fig=ROOT/'relatorio'/'figuras'; fig.mkdir(exist_ok=True)
rows={r['modelo']:r for r in csv.DictReader((ROOT/'resultados'/'metricas.csv').open())}
conf=json.loads((ROOT/'resultados'/'confusoes.json').read_text())
hist=list(csv.DictReader((ROOT/'resultados'/'historico.csv').open()))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':180})
classes=['avião','automóvel','pássaro','gato','cervo','cachorro','sapo','cavalo','navio','caminhão']
f,axs=plt.subplots(1,2,figsize=(10,4.7),layout='constrained')
for ax,name in zip(axs,['FP32','INT8']):
 a=np.array(conf[name]); im=ax.imshow(a,cmap='Blues',vmin=0,vmax=1000)
 ax.set(title=name,xlabel='Prevista',ylabel='Real',xticks=range(10),yticks=range(10),xticklabels=classes,yticklabels=classes);ax.tick_params(axis='x',labelrotation=55)
 for i in range(10):
  for j in range(10):ax.text(j,i,str(a[i,j]),ha='center',va='center',fontsize=6.5,color='white' if a[i,j]>500 else '#263645')
f.colorbar(im,ax=axs,shrink=.76,label='Imagens');f.savefig(fig/'confusao_comparada.png');plt.close(f)
f,ax=plt.subplots(figsize=(7.5,4.2),layout='constrained')
for n in ['E25FT','E50FT','E75FT']:
 h=[r for r in hist if r['modelo']==n]; base=n[:-2]; start=100*np.trace(np.array(conf[base]))/10000
 # Plot only validation values: the pre-fine-tuning test accuracy is deliberately not mixed in.
 ax.plot([int(r['epoca']) for r in h],[100*float(r['acc_val']) for r in h],marker='o',label=n)
ax.set(xlabel='Época de ajuste fino',ylabel='Acurácia de validação (%)',xticks=range(1,6),ylim=(0,100));ax.grid(alpha=.2);ax.legend();f.savefig(fig/'ajuste_fino.png');plt.close(f)
f,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
for n,r in rows.items():
 x=float(r['tamanho_kib']);y=100*float(r['acuracia']);ax.scatter(x,y,s=48);offset={'FP32':(5,8),'U25':(5,-12),'U50':(5,-3),'E25FT':(5,5),'INT8':(5,6),'E50FT':(5,-12)}.get(n,(5,5));ax.annotate(n,(x,y),xytext=offset,textcoords='offset points',fontsize=8)
ax.set(xlabel='Arquivo de pesos (KiB)',ylabel='Acurácia de teste (%)',ylim=(0,100),xlim=(0,510));ax.grid(alpha=.2);f.savefig(fig/'tradeoff.png');plt.close(f)
