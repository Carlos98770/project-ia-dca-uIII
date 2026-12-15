"""Gera os materiais com resultados reais; sem dados, produz versões explicitamente preliminares."""
import argparse,csv,json,shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
ROOT=Path(__file__).resolve().parents[1]

def esc(s):
    return ''.join({'&':r'\&','%':r'\%','_':r'\_','#':r'\#','$':r'\$','{':r'\{','}':r'\}','\\':r'\textbackslash{}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}.get(c,c) for c in str(s))
def fmt(v,d=2):return f'{float(v):.{d}f}'.replace('.',',')
def generate(out,prelim=False):
    rep=ROOT/'relatorio'; fig=rep/'figuras';fig.mkdir(exist_ok=True);pres=ROOT/'apresentacao'
    for p in fig.glob('*.png'):p.unlink()
    rows=[];meta={}
    if not prelim:
        meta=json.loads((out/'metadata.json').read_text());
        if meta['dataset']!='CIFAR-10':raise ValueError('Resultados sintéticos não podem integrar o relatório.')
        with (out/'metricas.csv').open() as f:rows=list(csv.DictReader(f))
        if len(rows)!=11 or set(r['modelo'] for r in rows)!={'FP32','INT8',*(f'{k}{n}' for k in ['U','E'] for n in [25,50,75]),*(f'E{n}FT' for n in [25,50,75])}:raise ValueError('Experimento incompleto')
        rmap={r['modelo']:r for r in rows};b=rmap['FP32'];q=rmap['INT8'];n=[r['modelo'] for r in rows];acc=lambda r:100*float(r['acuracia'])
        plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
        fig1,ax=plt.subplots(figsize=(9,4));ax.bar(n,[acc(r) for r in rows]);ax.set_ylabel('Acurácia (%)');ax.set_ylim(0,100);ax.tick_params(axis='x',rotation=35);fig1.tight_layout();fig1.savefig(fig/'acuracia.png');plt.close(fig1)
        fig1,ax=plt.subplots(figsize=(7,4));
        for label,prefix,suffix in [('Não estruturada','U',''),('Estruturada','E',''),('Estruturada + ajuste','E','FT')]:ax.plot([0,25,50,75],[acc(b)]+[acc(rmap[f'{prefix}{i}{suffix}']) for i in [25,50,75]],'o-',label=label)
        ax.set(xlabel='Poda nominal (%)',ylabel='Acurácia (%)',ylim=(0,100));ax.legend();ax.grid(alpha=.2);fig1.tight_layout();fig1.savefig(fig/'poda.png');plt.close(fig1)
        for col,name,y in [('tamanho_kib','tamanho','Arquivo state_dict (KiB)'),('latencia_ms','latencia','Latência mediana (ms)'),('throughput_img_s','throughput','Imagens/s (lote 64)')]:
            f,ax=plt.subplots(figsize=(8,3.8));ax.bar(n,[float(r[col]) for r in rows]);ax.set_ylabel(y);ax.tick_params(axis='x',rotation=35);f.tight_layout();f.savefig(fig/(name+'.png'));plt.close(f)
        conf=json.loads((out/'confusoes.json').read_text());f,ax=plt.subplots(figsize=(6,5));im=ax.imshow(conf['FP32'],cmap='Blues');f.colorbar(im,ax=ax);ax.set(xlabel='Classe prevista',ylabel='Classe real',xticks=range(10),yticks=range(10));f.tight_layout();f.savefig(fig/'confusao.png');plt.close(f)
        with (out/'historico.csv').open() as h:hist=[r for r in csv.DictReader(h) if r['modelo']=='FP32']
        f,ax=plt.subplots(figsize=(7,4));ax.plot([int(r['epoca']) for r in hist],[float(r['loss_treino']) for r in hist],label='Treino');ax.plot([int(r['epoca']) for r in hist],[float(r['loss_val']) for r in hist],label='Validação');ax.set(xlabel='Época',ylabel='Cross-entropy');ax.legend();f.tight_layout();f.savefig(fig/'treino.png');plt.close(f)
        table=lambda keys,headers: '\\begin{center}\\small\\begin{tabular}{l'+'r'*len(keys)+'}\\toprule Modelo & '+' & '.join(headers)+r'\\\midrule'+'\n'+'\n'.join(esc(r['modelo'])+' & '+' & '.join(fmt(float(r[k])*(100 if k in ['acuracia','f1_macro'] else 1),0 if k in ['parametros','macs','throughput_img_s'] else 2) for k in keys)+r'\\' for r in rows)+r'\bottomrule\end{tabular}\end{center}'
        reduction=lambda r,k:100*(1-float(r[k])/float(b[k]))
        best=min(rows,key=lambda r:float(r['latencia_ms']));small=min(rows,key=lambda r:float(r['tamanho_kib']));ftdelta=[acc(rmap[f'E{i}FT'])-acc(rmap[f'E{i}']) for i in (25,50,75)]
        summary=f"FP32: {fmt(acc(b))}\\% de acurácia. INT8: {fmt(acc(q))}\\%, diferença de {fmt(acc(q)-acc(b))} pontos percentuais e redução de {fmt(reduction(q,'tamanho_kib'))}\\% no arquivo. O menor arquivo foi {esc(small['modelo'])}; a menor latência mediana foi {esc(best['modelo'])}. O ajuste fino alterou a acurácia da poda estruturada de 25, 50 e 75\\% em {', '.join(fmt(x) for x in ftdelta)} pontos percentuais, respectivamente."
        tex=r'\subsection{Ambiente efetivamente utilizado}'+'\n'+esc(f"CPU: {meta['cpu']}; GPU de treino: {meta['gpu'] or 'não utilizada'}; PyTorch {meta['torch']}; backend {meta['backend']}; Python {meta['python']}; semente {meta['seed']}; épocas {meta['epochs']}; ajuste {meta['ft_epochs']}; lote de treino {meta['batch']}; threads {meta['threads']}; repetições de latência {meta['repeats']}.")+'\n'+r'\subsection{Desempenho preditivo e armazenamento}'+'\n'+table(['acuracia','f1_macro','tamanho_kib','tensores_kib','parametros'],[r'Acc. (\%)',r'F1 (\%)','KiB','Tensor KiB','Parâmetros'])+'\n'+r'\subsection{Desempenho computacional}'+'\n'+table(['latencia_ms','p95_ms','throughput_img_s','macs'],['P50 (ms)','P95 (ms)','img/s','MACs'])+'\n'+r'\subsection{Análise quantitativa}'+'\n'+summary+'\n'
        for a,caption in [('treino','Curvas de perda do baseline.'),('poda','Acurácia em função da fração podada.'),('tamanho','Tamanho serializado.'),('latencia','Latência mediana.'),('throughput','Vazão em lote 64.'),('confusao','Matriz de confusão do baseline (ordem de classes do dataset).')]:tex+=r'\begin{figure}[H]\centering\includegraphics[width=.72\linewidth]{figuras/'+a+r'.png}\caption{'+caption+r'}\end{figure}'+'\n'
        conclusion=summary+' Os resultados se restringem ao protocolo e ao hardware registrados; não demonstram desempenho em microcontroladores.'
        slide_summary=[f'FP32: {fmt(acc(b))}% | INT8: {fmt(acc(q))}%',f'INT8: redução de {fmt(reduction(q,"tamanho_kib"))}% no arquivo',f'Menor latência: {best["modelo"]} | menor arquivo: {small["modelo"]}']
        spoken=f'A rede original obteve {fmt(acc(b))} por cento de acurácia. A quantização alcançou {fmt(acc(q))} por cento, e a redução do arquivo foi de {fmt(reduction(q,"tamanho_kib"))} por cento. O modelo de menor latência foi {best["modelo"]}. O ajuste fino alterou a acurácia da poda estruturada em {", ".join(fmt(x) for x in ftdelta)} pontos percentuais, respectivamente. Observe as diferenças nos gráficos; compressão não implica necessariamente aceleração.'
    else:
        tex=r'\textbf{Resultados pendentes.} O treinamento no CIFAR-10 ainda não foi executado. Não há valores experimentais a declarar. A rotina de geração substituirá esta seção por tabelas, gráficos e análise quantitativa quando houver os arquivos completos de uma execução real. O teste de integração com tensores artificiais não constitui evidência de desempenho no CIFAR-10.'
        conclusion='A investigação ainda não permite uma conclusão empírica. As hipóteses serão confrontadas com as métricas da execução real. Esta versão não deve ser submetida como relatório final.'
        slide_summary=['Resultados pendentes da execução real no CIFAR-10.','Os gráficos serão gerados automaticamente.','Não utilizar números do teste artificial.'];spoken='[Após a execução, este trecho será preenchido automaticamente com as métricas reais. Não gravar a versão preliminar.]'
    (rep/'resultados.tex').write_text(tex,encoding='utf-8');(rep/'conclusao.tex').write_text(conclusion,encoding='utf-8');(rep/'status.tex').write_text('\\newcommand{\\statusRelatorio}{'+('VERSÃO PRELIMINAR -- EXPERIMENTOS PENDENTES' if prelim else 'RELATÓRIO EXPERIMENTAL')+'}',encoding='utf-8')
    # Apresentação editável. Gráficos são inseridos apenas após a execução real.
    prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
    navy=RGBColor(15,31,52);teal=RGBColor(0,124,125);gray=RGBColor(55,72,89)
    def text(sl,x,y,w,h,s,size=22,bold=False,color=navy):
        tf=sl.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)).text_frame;tf.word_wrap=True;p=tf.paragraphs[0];p.text=s;p.font.name='Aptos';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=color
    def slide(title,lines,images=()):
        sl=prs.slides.add_slide(prs.slide_layouts[6]);sl.background.fill.solid();sl.background.fill.fore_color.rgb=RGBColor(248,250,252)
        sh=sl.shapes.add_shape(MSO_SHAPE.RECTANGLE,0,0,Inches(13.333),Inches(.13));sh.fill.solid();sh.fill.fore_color.rgb=teal;sh.line.fill.background()
        text(sl,.55,.42,12.2,.85,title,33,True)
        for i,line in enumerate(lines):text(sl,.65,1.55+i*.92,6.1 if images else 12, .86,line,23,False,gray)
        if images:
            for i,im in enumerate(images):sl.shapes.add_picture(str(fig/im),Inches(7.0),Inches(1.45+i*2.5),width=Inches(5.7),height=Inches(2.4))
        text(sl,.65,7.0,12,.3,f'UFRN / DCA  •  Carlos Eduardo Medeiros da Silva  •  {len(prs.slides):02d}',12,False,gray)
    slide('Otimização de CNNs no CIFAR-10',['Inteligência Artificial — Unidade III','Carlos Eduardo Medeiros da Silva | 20250070673','Prof. Marcelo A. C. Fernandes | UFRN','Trabalho individual'+(' — versão preliminar' if prelim else '')])
    slide('Problema e objetivo',['Reduzir custo de inferência sem perder capacidade preditiva.','CIFAR-10: 60 mil imagens RGB de 32 × 32, 10 classes.','45 mil treino | 5 mil validação | 10 mil teste.','CNN: Conv–BN–ReLU–MaxPool × 3; 32, 64 e 128 filtros.'])
    slide('Estratégias de otimização',['FP32: referência treinada com AdamW e cross-entropy.','Poda não estruturada: zera 25%, 50% e 75% dos pesos.','Poda estruturada: remove filtros e ajusta canais seguintes.','Fine-tuning: recupera desempenho após poda estruturada.','INT8 estático: fusão, calibração e conversão.'])
    slide('Protocolo experimental',['11 configurações derivadas do mesmo baseline.','Treino GPU quando disponível; avaliação de todas em CPU.','Acurácia, F1 macro, KiB, MACs e memória estimada.','Latência P50/P95 (lote 1) e vazão (lote 64).','Mesmos dados, threads e aquecimento; teste sem ajuste.'])
    slide('Resultados: desempenho preditivo',slide_summary,() if prelim else ('poda.png','treino.png'))
    slide('Resultados: eficiência e demonstração',['Compare o tamanho, a latência e a vazão.','Abra metricas.csv e execute demo.py com um modelo salvo.','Verifique que pesos zerados não reduzem as dimensões densas.'],() if prelim else ('tamanho.png','latencia.png'))
    slide('Discussão e conclusão',['Eficiência depende do hardware, da representação e do lote.','Limitações: uma semente, memória de tensores e CPU.','Trabalho futuro: múltiplas sementes, QAT e hardware embarcado.','Referências: Krizhevsky (2009), Han et al. (2016), Jacob et al. (2018).'])
    prs.save(pres/'apresentacao.pptx')
    roteiro=f'''# Roteiro individual — 4min40s\nCarlos Eduardo Medeiros da Silva — 20250070673\n\n## 00:00–00:30 | Slide 1\nOlá, sou Carlos Eduardo Medeiros da Silva, aluno de Inteligência Artificial. Neste trabalho, investiguei como reduzir o custo computacional de redes neurais convolucionais sem comprometer excessivamente a classificação. O tema é otimização e eficiência computacional, com foco em poda e quantização.\n\n## 00:30–01:10 | Slide 2\nUtilizei o CIFAR-10, que reúne sessenta mil imagens coloridas de trinta e dois por trinta e dois pixels, divididas em dez classes. Separei quarenta e cinco mil imagens para treinamento, cinco mil para validação e dez mil para teste. A arquitetura possui três blocos convolucionais, cada um com normalização, ReLU e max pooling, seguidos por uma camada linear de dez saídas.\n\n## 01:10–01:55 | Slide 3\nA primeira configuração é a rede original em ponto flutuante de trinta e dois bits. Na poda não estruturada, zero os menores pesos em magnitude, mas mantenho as dimensões das matrizes. Na poda estruturada, removo filtros completos com base na norma L1 e adapto as camadas seguintes. Comparei três porcentagens de poda e investiguei também o ajuste fino da rede reduzida. Por último, a quantização estática usa amostras de calibração do treino para estimar as escalas e converter as operações para inteiros de oito bits.\n\n## 01:55–02:25 | Slide 4\nPara garantir uma comparação controlada, derivei onze configurações do mesmo modelo treinado. Usei a validação para selecionar os checkpoints e mantive o teste separado. Todos os benchmarks foram realizados em CPU, sob as mesmas condições. Medi acurácia, F1 macro, tamanho do arquivo, memória estimada dos tensores, latência e vazão.\n\n## 02:25–03:15 | Slide 5\n{spoken}\n\n## 03:15–04:00 | Slide 6 e terminal\nAgora mostro o arquivo de métricas gerado pelo código. Cada linha corresponde a uma configuração. No terminal, executo a demonstração com um dos modelos exportados, que retorna as classes previstas para imagens do conjunto de teste. O arquivo de pesos e as medidas de latência permitem distinguir compressão de aceleração. [Mostre o terminal e o gráfico; não treine durante o vídeo.]\n\n## 04:00–04:40 | Slide 7\nA principal questão é o compromisso entre precisão e eficiência. Zerar pesos não garante ganho de desempenho em operações densas. Remover filtros reduz o número de operações, enquanto a quantização reduz a precisão numérica e depende das instruções suportadas pelo processador. Como limitações, utilizei uma única semente e estimei a memória dos tensores, sem medir o pico total de RAM. Trabalhos futuros incluem mais sementes, treinamento consciente da quantização e avaliação em hardware embarcado. Obrigado.\n\n**Antes de gravar:** ensaie com cronômetro, valide os números, explique a comparação observada e cite as referências e o uso de IA no relatório.\n'''
    (pres/'roteiro.md').write_text(roteiro,encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='resultados');p.add_argument('--preliminar',action='store_true');a=p.parse_args();generate(Path(a.out),a.preliminar)
