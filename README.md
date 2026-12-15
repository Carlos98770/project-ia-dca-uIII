# Otimização de CNNs no CIFAR-10 — Inteligência Artificial / UFRN
Carlos Eduardo Medeiros da Silva — matrícula 20250070673 — projeto individual.

## Estado da entrega
Experimentos reais concluídos no Google Colab: Tesla T4, 25 épocas, cinco épocas de ajuste fino por variante, benchmark CPU. Os arquivos CSV/JSON e modelos exportados são os originais enviados pelo aluno. O relatório compilado inclui análise crítica e figuras adicionais. Faltam somente revisão pelo aluno, links do repositório e vídeo.

## Caminho recomendado: Google Colab
1. Abra `executar_colab.ipynb` em https://colab.research.google.com/ (Arquivo > Fazer upload de notebook).
2. Selecione Ambiente de execução > Alterar tipo de ambiente > GPU, se disponível.
3. Execute as células em ordem. A primeira solicita o ZIP `cifar10_projeto_completo.zip`. O treinamento padrão é 25 épocas e 5 de ajuste fino por variante estruturada. O tempo depende do ambiente e da GPU; não há garantia de disponibilidade gratuita.
4. Baixe o ZIP produzido ao final. Ele contém métricas reais, modelos, figuras, slides, roteiro e LaTeX atualizado. Se o LaTeX não estiver instalado no ambiente, envie o ZIP Overleaf gerado ao site https://www.overleaf.com/ e compile `relatorio.tex` com pdfLaTeX.
5. Revise as métricas, a discussão e a conclusão. Teste `demo.py`. Publique código e vídeo e insira os links no preâmbulo do LaTeX (`\repositorio`, `\video`), recompile e envie só o PDF final ao SIGAA. Prazo 17/12/2026 23h59.

## Execução local
Python e versões compatíveis de PyTorch/Torchvision. A execução real usou Python 3.13.18, PyTorch 2.14.1+cu130 e Torchvision 0.29.1+cu130 (conforme saída do Colab). O teste de integração anterior usou PyTorch 2.10.0+cpu e Torchvision 0.25.0+cpu. Instale o par compatível para sua GPU conforme https://pytorch.org/get-started/locally/ se necessário. No diretório do projeto:

```bash
python -m pip install -r requirements.txt
python src/run.py --smoke --out smoke_test
python src/run.py --epochs 25 --ft-epochs 5 --out resultados
python src/materials.py --out resultados
python src/figuras_complementares.py
python src/demo.py --model INT8 --out resultados
```

O smoke test é opcional e nunca deve ser reportado como experimento real. `--device cpu` força treino CPU; `--workers 0` pode ajudar em Windows. `--threads 1` fixa threads para benchmark. Para diagnóstico rápido com dados reais, pode reduzir épocas, mas documente a configuração efetivamente utilizada e não compare execuções com condições diferentes. Em Colab, use `--workers 2`. A quantização e a inferência são CPU. Se o backend INT8 não estiver disponível, a execução falha explicitamente em vez de simular resultados.

## Organização
- `src/model.py`: CNN, poda global, reconstrução de filtros, quantização estática, MACs e memória.
- `src/data.py`: CIFAR-10, partição estratificada, normalização, augmentation e calibração.
- `src/run.py`: treino, ajuste fino, benchmark, métricas, exportação dos modelos.
- `src/materials.py`: gera gráficos, tabelas LaTeX, análise quantitativa, PowerPoint e roteiro Markdown.
- `src/demo.py`: carrega um modelo TorchScript e classifica dez imagens reais.
- `relatorio/`: relatório em LaTeX. Após a geração, compile duas vezes com `pdflatex relatorio.tex` nesse diretório.
- `apresentacao/`: slides e roteiro atualizáveis.
- `resultados/`: criado após execução; CSVs, JSON, checkpoints e modelos TorchScript. O arquivo `metadata.json` só é gravado após todas as variantes completarem.

## Protocolo
11 configurações: FP32, U25/U50/U75, E25/E50/E75, E25FT/E50FT/E75FT e INT8. Semente 3606, 45k/5k/10k treino/val/teste; calibração apenas em dados do treino. As medidas de memória são estimativas dos tensores serializados, não pico de RAM. Benchmarks em CPU (mesmo hardware e lote); não extrapole para ESP32. Os MACs são contagem teórica densa.

## Transparência
A IA generativa auxiliou na implementação e redação, conforme permitido pelo enunciado. A validação, interpretação e apresentação são responsabilidade do aluno. O relatório inclui declaração de uso de IA e campos pendentes para os links.

## Revisão final
O gerador original `materials.py` recria a seção de resultados e os slides automáticos; sobrescreve arquivos editados da versão final. Preserve uma cópia do relatório antes de regenerar. O contador de coeficientes original omite os 10 vieses finais; a ressalva está documentada no PDF, sem editar os dados brutos. As medições de desempenho não foram repetidas nesta revisão.

Para recriar os slides revisados após gerar as figuras, use `python src/apresentacao_final.py`. Para preservar o texto revisado do relatório, não execute `materials.py` sobre a versão final sem backup.
