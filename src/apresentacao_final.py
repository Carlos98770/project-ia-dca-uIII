"""Apresentação individual revisada, baseada no CSV original."""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from PIL import Image
import csv
ROOT=Path(__file__).resolve().parents[1]; fig=ROOT/'relatorio'/'figuras'; out=ROOT/'apresentacao'
r={x['modelo']:x for x in csv.DictReader((ROOT/'resultados'/'metricas.csv').open())}
prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
NAVY='152C42';TEAL='087E80';GRAY='526575';BG='F7F9FB';WHITE='FFFFFF';LINE='D7E2E9'
def rgb(x):return RGBColor.from_string(x)
def text(sl,x,y,w,h,s,size=20,bold=False,color=NAVY):
 tf=sl.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)).text_frame;tf.word_wrap=True;tf.margin_left=tf.margin_right=Inches(0);tf.margin_top=tf.margin_bottom=Inches(0);p=tf.paragraphs[0];p.text=s;p.font.name='Aptos';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=rgb(color)
def rect(sl,x,y,w,h,fill=WHITE,line=LINE):
 sh=sl.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h));sh.fill.solid();sh.fill.fore_color.rgb=rgb(fill);sh.line.color.rgb=rgb(line);return sh
def slide(title,sub=None):
 sl=prs.slides.add_slide(prs.slide_layouts[6]);sl.background.fill.solid();sl.background.fill.fore_color.rgb=rgb(BG);rect(sl,0,0,13.333,.1,TEAL,TEAL);text(sl,.6,.37,12.1,.7,title,31,True)
 if sub:text(sl,.62,1.12,12.05,.4,sub,17,False,GRAY)
 text(sl,.62,7.04,12.0,.26,f'UFRN  /  DCA  •  IA — Unidade III  •  Carlos Eduardo  |  {len(prs.slides):02}',11,False,GRAY);return sl
def pic(sl,name,x,y,w,h):
 p=fig/name; iw,ih=Image.open(p).size;scale=min(w/iw,h/ih);ww,hh=iw*scale,ih*scale;sl.shapes.add_picture(str(p),Inches(x+(w-ww)/2),Inches(y+(h-hh)/2),width=Inches(ww),height=Inches(hh))
def item(sl,x,y,w,title,desc):
 text(sl,x,y,w,.45,title,22,True,TEAL);text(sl,x,y+.51,w,.85,desc,18,False,NAVY)
# 1
s=slide('Otimização de CNNs no CIFAR-10','Tema 4 · Otimização e eficiência computacional')
text(s,.7,2.05,11.6,1.45,'Poda, quantização e o compromisso entre acurácia e eficiência',36,True)
text(s,.7,4.17,11.4,.55,'Carlos Eduardo Medeiros da Silva  |  20250070673',23,True,TEAL)
text(s,.7,4.95,11.4,1,'Projeto individual · Inteligência Artificial\nProf. Marcelo A. C. Fernandes · UFRN · 2026',20,False,GRAY)
# 2
s=slide('Dados e arquitetura','Classificação de dez categorias de objetos, veículos e animais')
for x,v,l in [(0.65,'45.000','Treinamento'),(4.72,'5.000','Validação'),(8.79,'10.000','Teste')]:
 rect(s,x,1.85,3.88,1.17);text(s,x+.18,1.98,3.5,.55,v,30,True,TEAL);text(s,x+.18,2.55,3.5,.33,l,16,False,GRAY)
text(s,.7,3.35,12,.45,'CNN própria • RGB 32 × 32 • 60.000 imagens',22,True)
labels=['Entrada\n3 × 32 × 32','Bloco 1\n32 × 16 × 16','Bloco 2\n64 × 8 × 8','Bloco 3\n128 × 4 × 4','Linear\n10 classes']
for i,l in enumerate(labels):
 x=.7+i*2.45;rect(s,x,4.1,2.15,1.12,'E5F2F2' if i in (1,2,3) else WHITE);text(s,x+.12,4.31,1.93,.75,l,16,True)
 if i<4:text(s,x+2.17,4.48,.25,.45,'→',17,True,TEAL)
text(s,.7,5.65,12,.7,'Cada bloco: Conv 3 × 3 → BatchNorm → ReLU → MaxPool 2 × 2.',18,False,GRAY)
# 3
s=slide('Três formas de otimizar','Comparação em 11 configurações derivadas do mesmo baseline')
item(s,.7,1.8,5.9,'Poda não estruturada','Zerar 25%, 50% ou 75% dos pesos de menor magnitude. A matriz permanece densa.')
item(s,6.85,1.8,5.7,'Poda estruturada','Remover filtros por norma L1 e reconstruir os canais das camadas seguintes.')
item(s,.7,4.03,5.9,'Fine-tuning','Cinco épocas adicionais para adaptar os pesos restantes após a poda estrutural.')
item(s,6.85,4.03,5.7,'Quantização estática INT8','Fusão Conv–BN–ReLU, calibração com dados de treino e conversão para operações inteiras.')
# 4
s=slide('Protocolo experimental','Treino na Tesla T4 • inferência no Xeon 2,00 GHz (uma thread)')
item(s,.7,1.85,6,'Treinamento','25 épocas, AdamW, lote 128, semente 3606. Checkpoint por menor perda de validação.')
item(s,6.9,1.85,5.6,'Avaliação preditiva','Acurácia e F1 macro nas mesmas 10.000 imagens de teste.')
item(s,.7,4.05,6,'Benchmark em CPU','10 aquecimentos; 100 medidas de lote 1; 20 de lote 64. Mediana, P95 e vazão.')
item(s,6.9,4.05,5.6,'Eficiência','Tamanho serializado, bytes dos tensores e MACs teóricos. Sem medição de pico de RAM.')
# 5
s=slide('Poda: ajuste fino recupera a acurácia','Resultados reais • teste CIFAR-10')
pic(s,'poda.png',.55,1.65,7.7,4.9)
text(s,8.55,1.8,4.15,.46,'25% de filtros',22,True,TEAL);text(s,8.55,2.35,4.2,.72,'20,71% → 80,04%',26,True)
text(s,8.55,3.2,4.15,.46,'50% de filtros',22,True,TEAL);text(s,8.55,3.74,4.2,.72,'12,18% → 75,21%',26,True)
text(s,8.55,4.6,4.15,.46,'75% de filtros',22,True,TEAL);text(s,8.55,5.14,4.2,.72,'10,02% → 59,43%',26,True)
# 6
s=slide('INT8: compressão com acurácia preservada','FP32: 80,97% de acurácia  |  INT8: 80,90%')
for x,v,l in [(0.7,'−72,52%','Tamanho do arquivo'),(4.78,'2,19×','Aceleração mediana'),(8.86,'2.720 img/s','Vazão INT8 (lote 64)')]:
 rect(s,x,1.66,3.77,1.1);text(s,x+.15,1.79,3.47,.48,v,27,True,TEAL);text(s,x+.15,2.28,3.47,.36,l,16,False,GRAY)
pic(s,'tamanho.png',.6,2.98,6.0,3.25);pic(s,'latencia.png',6.7,2.98,6.0,3.25)
text(s,.72,6.49,12,.36,'Demonstração: python src/demo.py --model INT8 --out resultados',16,True)
# 7
s=slide('Conclusões e limitações','O melhor modelo depende da restrição de implantação')
item(s,.7,1.75,6,'INT8: melhor equilíbrio observado','Quase a mesma acurácia, modelo menor e menor latência na CPU avaliada.')
item(s,6.9,1.75,5.6,'E75FT: máxima vazão','0,367 ms e 7.190 img/s, mas perda de 21,54 pontos percentuais de acurácia.')
item(s,.7,3.73,6,'Poda densa ≠ aceleração garantida','Zeros não alteram dimensões nem MACs; o benchmark pode sofrer variação de carga.')
item(s,6.9,3.73,5.6,'Próximos passos','Mais sementes, ordem de benchmark alternada, RAM real, energia e hardware embarcado.')
text(s,.7,5.85,12,.7,'Referências: Krizhevsky (2009); Han et al. (2016); Li et al. (2017); Jacob et al. (2018).\nUso de IA generativa declarado no relatório.',15,False,GRAY)
prs.save(out/'apresentacao.pptx')
