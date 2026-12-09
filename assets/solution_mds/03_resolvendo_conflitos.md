## Descrição técnica

### 1. Equipe e resumo da abordagem

**Equipe no Kaggle:** *Resolvendo conflitos*

| Nome | Matrícula / e-mail |
|---|---|
| Felipe Lustosa Cavalcanti de Andrade | flca2@softex.cin.ufpe.br |
| Matheus Henrique de Souza Passos | mhsp@softex.cin.ufpe.br |

Usamos a U-Net com encoder ResNet18 pré-treinado na ImageNet do notebook base, com o encoder descongelado, loss BCE + Dice, augmentation mais forte (zoom e cor por canal) e EMA dos pesos, treinando o cosseno inteiro sem early stopping. Cada versão mudou uma coisa só, e as decisões foram tomadas pela validação separada por grupo de cena (v1 a v6). A versão final é a receita da v6 retreinada com todos os dados (treino + validação). Melhor submissão: **IoU público 0,9423 (Score 95,92)**, latência mediana de 86,5 ms no teste e 54,98 MiB, então E = C = 1.

### 2. Dados

- **Conjunto:** 2474 imagens 256×256 em 344 grupos de cena, de duas fontes: spray-hops (1652 imagens, só 30 cenas) e grass-paths (822 imagens, 314 cenas). O caminho ocupa cerca de 30% dos pixels.
- **Divisão:** `GroupShuffleSplit` com 20% dos grupos na validação (`random_state=42`). Treino: 1940 imagens / 275 grupos. Validação: 534 imagens / 69 grupos (170 grass-paths, 364 spray-hops). Nenhum grupo cai nos dois lados, então cenas quase iguais não vazam para a validação.
- **Pré-processamento:** normalização com média e desvio da ImageNet, sem redimensionar.
- **Augmentation (só no treino):**
  - flip horizontal pareado (imagem e máscara, p = 0,5);
  - brilho (±25) e contraste (0,75–1,25), só na imagem;
  - zoom (p = 0,5): recorta 80–100% da imagem em posição aleatória e volta para 256×256, bilinear na imagem e *nearest* na máscara;
  - cor: um fator aleatório de 0,85–1,15 em cada canal RGB, só na imagem.
- **Versão final:** `FULL_DATA=True`, treino com as 2474 imagens.

### 3. Modelo

U-Net com encoder ResNet18 (ImageNet): `stem` e `layer1`–`layer4` geram mapas de H/2 a H/32. O decoder tem 4 blocos que fazem upsample bilinear ×2, concatenam o *skip* de mesma resolução e aplicam duas convoluções 3×3 + BatchNorm + ReLU. A cabeça faz um último upsample e uma convolução 1×1 para 1 canal de logits. São 14,39 M parâmetros, todos treináveis (o encoder foi descongelado a partir da v2), e o arquivo de pesos tem 54,98 MiB em FP32.

### 4. Treinamento

- **Loss:** `BCEDiceLoss` = BCE + 1,0 · (1 − soft Dice), com o Dice calculado sobre o lote inteiro (`smooth=1`). A classe herda de `BCEWithLogitsLoss`.
- **Otimizador:** AdamW, `lr=3e-4`, `weight_decay=1e-4`, batch 16.
- **Scheduler:** cosseno com `T_max=35`, 35 épocas.
- **Early stopping:** desligado (`patience=None`). São salvos os pesos da última época.
- **EMA:** média móvel exponencial dos pesos (`ema_decay=0.999`, com aquecimento no início), atualizada a cada passo. O modelo validado e salvo é o EMA.
- **Limiar:** 0,5. **Semente:** 42. Treino em GPU do Kaggle, ~25 s por época (v6) e ~29 s na final.

### 5. Resultados

| | IoU treino (eval) | IoU validação | Dice | Precisão | Revocação | IoU público |
|---|---|---|---|---|---|---|
| v6 (validação separada) | 0,9653 | 0,9407 | 0,9694 | 0,9663 | 0,9726 | 0,9391 (Score 95,70) |
| final (todos os dados) | 0,9654 | 0,9695\* | 0,9845\* | 0,9816\* | 0,9875\* | **0,9423 (Score 95,92)** |

\* A versão final treinou com as imagens de validação, então esses números não medem generalização. Para ela, o que vale é o IoU público.

Limiar escolhido: 0,5 (na v6, o melhor da varredura foi 0,45, com ganho de só +0,0001). Latência mediana na CPU com 4 threads: 89,3 ms na validação (v6) e 86,5 ms no teste (final). Tamanho: 54,98 MiB.

### 6. Histórico de versões

| Versão | Mudança | IoU val | IoU público | Efeito |
|---|---|---|---|---|
| v1 | baseline, encoder congelado, BCE, 15 épocas | 0,9387 | 0,9345 | sem overfitting (gap 0,002), modelo limitado |
| v2 | encoder descongelado, 30 épocas | 0,9384 | 0,9358 | treino subiu, validação igual, mais falso positivo |
| v3 | augmentation forte (zoom + cor) | 0,9403 | 0,9372 | ganho pequeno, melhor no spray-hops |
| v4 | BCE + Dice (rodou sem a augmentation forte, por engano) | 0,9417 | 0,9372 | público igual à v3, gap de 0,026 |
| v5 | augmentation forte + BCE + Dice | 0,9399 | 0,9380 | overfitting menor (gap 0,016) |
| v6 | cosseno inteiro sem early stopping + EMA | 0,9407 | 0,9391 | validação sem viés de escolha de época, curva estável |
| final | receita da v6 com todos os dados | 0,9695\* | 0,9423 | melhor público (+0,0032) |

**Tentado e descartado:**
- trocar o limiar, porque 0,5 já era o melhor em todas as versões;
- early stopping, porque ele cortava o treino com o LR ainda alto e inflava a validação ao escolher a melhor época;
- ResNet34, que não foi testada: na sessão só com CPU a ResNet18 já leva ~125 ms, e a ResNet34 ficaria perto do limite de 250 ms.

### 7. Diagnóstico

Na v6, a validação subiu até o pico de 0,9416 na época 20 e caiu devagar até 0,9407 na época 35. Nesse período o treino corrente continuou subindo (0,9527 → 0,9619) e a val loss passou do mínimo de 0,090 para 0,095. O gap em modo eval ficou em 0,0246, um overfitting leve nas épocas finais, que o EMA e a augmentation seguram. IoU, Dice, precisão e revocação contam a mesma história. O erro dominante é falso positivo (362.725 px contra 293.221 px de FN): o modelo pinta um pouco além da borda do caminho. As fontes ficaram próximas (grass-paths 0,9440, spray-hops 0,9397). Também não há cauda de imagens ruins: nenhuma imagem abaixo de 0,5 e 0,6% abaixo de 0,7. A acurácia não serve aqui, porque prever tudo como fundo já dá 69,4% de acurácia com IoU zero.

### 8. Limitações e o que faríamos com mais tempo

- A validação é um único split, e o spray-hops tem só ~6 cenas nela. Diferenças de 0,001–0,002 entre versões estão dentro do ruído. Com mais tempo, usaríamos `GroupKFold`.
- O falso positivo continua dominante. Testaríamos uma loss que penaliza mais o FP (por exemplo, Tversky).
- Na v6 a validação teve o pico na época 20. Testaríamos um cosseno mais curto (~20–25 épocas).
- Há folga de latência (~87 ms contra o limite de 250 ms), então caberia um encoder maior, desde que a latência medida continue abaixo do limite.
- O treino em GPU não é reprodutível bit a bit: duas execuções da final, com a mesma semente, diferiram em ~0,001 de IoU.

### 9. Reprodutibilidade

1. **Treino:** GPU e internet ligadas (para baixar os pesos ImageNet), `TRAIN = True`, `FULL_DATA = True` e o `CFG` do notebook. O arquivo `best_model.pt` é gerado na pasta de trabalho.
2. **Pesos:** salvar o `best_model.pt` como Dataset privado do Kaggle.
3. **Submissão:** CPU, internet desligada, `TRAIN = False` e `WEIGHTS_PATH` apontando para o Dataset. O notebook gera o `submission.csv` com o benchmark original.
4. **Semente:** fixada em 42 (`set_seed`). O split por grupo usa `random_state=42`.