# Roteiro individual — 4min40s
Carlos Eduardo Medeiros da Silva — 20250070673

## 00:00–00:25 | Slide 1 — Introdução
Olá, sou Carlos Eduardo Medeiros da Silva. O meu trabalho investiga a otimização de redes neurais convolucionais por meio de poda e quantização. A ideia é avaliar se conseguimos reduzir o tamanho e o tempo de inferência de uma rede sem comprometer demais a sua capacidade de classificação.

## 00:25–01:00 | Slide 2 — Dados e arquitetura
Utilizei o CIFAR-10, uma base de sessenta mil imagens coloridas, de trinta e dois por trinta e dois pixels, divididas em dez categorias. Separei quarenta e cinco mil imagens para treino, cinco mil para validação e dez mil para teste. A CNN tem três blocos convolucionais, com trinta e dois, sessenta e quatro e cento e vinte e oito filtros. Cada bloco possui normalização, ReLU e max pooling. No final, a camada linear gera dez saídas.

## 01:00–01:45 | Slide 3 — Técnicas
Comparei três intensidades de poda. Na não estruturada, zero os pesos de menor magnitude, mas mantenho o tamanho das matrizes. Na estruturada, removo filtros inteiros e reconstruo as camadas seguintes. Também avaliei cinco épocas de ajuste fino depois dessa remoção. Por último, na quantização estática, utilizo dados de calibração para definir as escalas numéricas e converter as operações para inteiros de oito bits. Com o modelo original, são onze configurações.

## 01:45–02:15 | Slide 4 — Metodologia
O treinamento original foi feito na GPU Tesla T4, em vinte e cinco épocas. Escolhi o checkpoint pela menor perda de validação e reservei o teste para a avaliação final. Todos os modelos foram avaliados na mesma CPU com uma thread. Medi acurácia, F1 macro, tamanho, latência e vazão, além de estimativas de memória dos tensores e operações.

## 02:15–03:00 | Slide 5 — Resultados da poda
A rede original alcançou 80,97 por cento. A poda não estruturada de 25 por cento manteve 80,76, mas não reduziu o arquivo, porque os zeros permanecem em matrizes densas. A poda estrutural, sem ajuste, comprometeu muito a classificação. No caso de 25 por cento, a acurácia caiu para 20,71, mas depois do ajuste fino voltou para 80,04. Com 50 por cento de poda, o ajuste recuperou a acurácia para 75,21. Isso mostra a importância de readaptar os pesos após a remoção de filtros.

## 03:00–03:45 | Slide 6 — INT8 e demonstração
A quantização foi a alternativa mais equilibrada: alcançou 80,90 por cento de acurácia, reduziu o arquivo de pesos em 72,52 por cento e apresentou latência mediana aproximadamente 2,19 vezes menor. A vazão aumentou de 1.143 para 2.720 imagens por segundo. Agora, na demonstração, carrego o modelo INT8 que já foi exportado e comparo suas previsões com os rótulos reais de dez imagens de teste.

**Ação na tela (não ler):** mostre o gráfico, depois a saída do comando `python src/demo.py --model INT8 --out resultados` já executado no Colab. Não treine novamente durante a gravação. Se precisar, rode a célula de demonstração do notebook antes de iniciar o OBS.

## 03:45–04:40 | Slide 7 — Conclusão
Concluo que a escolha depende do objetivo. A quantização ofereceu o melhor equilíbrio neste ambiente, enquanto a poda estrutural de 75 por cento com ajuste fino teve a menor latência e a maior vazão, mas perdeu mais de vinte e um pontos percentuais de acurácia. Zerar pesos, por si só, não garante uma aceleração. Como limitações, utilizei uma única semente, um único ambiente de CPU e uma estimativa de memória, sem medir o pico de RAM. Para trabalhos futuros, seria interessante repetir os benchmarks, medir energia e investigar a execução em dispositivos embarcados. As referências e a declaração de uso de IA estão no relatório. Obrigado.

**Antes de gravar:** confira a saída da demonstração, ensaie com cronômetro e ajuste as pausas para ficar entre 4 e 5 minutos. Não leia as instruções de tela em voz alta.
