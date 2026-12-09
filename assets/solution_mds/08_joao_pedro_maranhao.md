# Descrição Técnica — Crop Row Path Segmentation Challenge

## 1. Equipe e resumo da abordagem

Participação individual de **João Pedro Maranhão** (matrícula `20262005702`; `jpamm@softex.cin.ufpe.br`; equipe no Kaggle: `joao_pedro_maranhao`). A solução resolve a segmentação binária de caminhos navegáveis entre fileiras agrícolas (`256×256`, `0` = fundo, `1` = caminho) com uma **U-Net com encoder ResNet18 pré-treinado na ImageNet**, buscando maximizar o IoU mantendo latência em CPU abaixo de `250 ms` e tamanho abaixo de `100 MiB`. A estratégia combinou validação agrupada por cena, baseline com encoder congelado (`v1`) e teste controlado de *fine-tuning* completo (`v2`).

## 2. Dados

O conjunto de treino possui **2.474 imagens RGB (`256×256`)** em **344 grupos de cena** de duas fontes: `spray-hops` (1.652 imagens, caminho em solo) e `grass-paths` (822 imagens, caminho em grama); o teste contém **842 imagens**. A classe caminho ocupa **29,2%** dos pixels no treino (`70,8%` fundo).

Para evitar vazamento de cenas quase duplicadas entre treino e validação, aplicou-se `GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)` sobre `group`, gerando **1.940 imagens de treino (275 grupos)** e **534 de validação (69 grupos)** sem interseção de grupos. No pré-processamento, normalizam-se os canais RGB pela média `[0.485, 0.456, 0.406]` e desvio-padrão `[0.229, 0.224, 0.225]` da ImageNet, convertendo as máscaras para tensores `float32` `(1, 256, 256)`. No treino, usa-se *augmentation* fotométrica (contraste uniforme `[0.75, 1.25]` e brilho `[-25, 25]` apenas na imagem) e geométrica pareada (*flip* horizontal com `p = 0,5` em imagem e máscara).

## 3. Modelo

Adotou-se a **`UNetResNet18`**: o encoder ResNet18 pré-treinado (`ResNet18_Weights.IMAGENET1K_V1`) produz mapas em cinco escalas (`H/2` a `H/32`), e o decoder reconstrói `256×256` via quatro `UpBlock`s (upsampling bilinear `2×`, concatenação das *skip connections* `s3 → s2 → s1 → s0` no eixo dos canais e dupla convolução `3×3` com `BatchNorm2d` e `ReLU`), finalizando com `Upsample(2×) + Conv2d(64, 1, kernel_size=1)` para 1 canal de logits. O modelo totaliza **14,39 milhões de parâmetros** (`54,97 MiB` em FP32). Na `v1`, o encoder ficou congelado (com `BatchNorm` em modo `eval`), somando **3,21 M parâmetros treináveis**; na `v2`, o encoder foi liberado (**14,39 M treináveis**).

## 4. Treinamento

Utilizou-se `BCEWithLogitsLoss` pixel a pixel (sem classe `void`), otimizador **AdamW** (`weight_decay=1e-4`) sobre parâmetros treináveis, `batch_size=16`, `n_epochs=15`, `CosineAnnealingLR(T_max=15)` e *early stopping* (`patience=5`) monitorando o IoU acumulado de validação e salvando `best_model.pt`. Na `v1`, usou-se `lr=3e-4` (`freeze_encoder=True`); na `v2`, `lr=1e-4` (`freeze_encoder=False`).

## 5. Resultados

Em modo `eval` (sem *augmentation*, limiar `0,50`), os resultados na melhor versão local (**`v1`**) e na **`v2`** foram:
- **`v1` (melhor época 14):** IoU treino `0.9473` | **IoU validação `0.9388`** (gap `+0.0085`) | Dice `0.9684` | Precisão `0.9658` | Revocação `0.9711` | Acurácia `0.9807` | Limiar `0.50` (ótimo na varredura `0.45`: `0.9390`) | Latência mediana CPU (4 threads, batch 1): **`43,1 ms`** (val) / **`43,2 ms`** (teste), $E = 1.000$ | Tamanho **`54,97 MiB`**, $C = 1.000$ | **Score local estimado: `95,68`**.
- **`v2` (melhor época 9, *early stopping* na 14):** IoU treino `0.9545` | **IoU validação `0.9382`** (gap `+0.0163`) | Dice `0.9681` | Precisão `0.9678` | Revocação `0.9684` | Acurácia `0.9805` | Limiar `0.50` (varredura `0.45`: `0.9388`) | Latência mediana CPU: **`44,3 ms`** (val) / **`44,0 ms`** (teste), $E = 1.000$ | Tamanho **`54,97 MiB`**, $C = 1.000$ | **Score local estimado: `95,63`**.
- **Submissão oficial no Kaggle (`crop-row-submissao-v1`, CPU sem internet, pesos `v1` em FP16 = `27,51 MiB`):** latência mediana oficial na CPU do Kaggle de **`127,0 ms`** ($E = 1.000$, $C = 1.000$), **Score público `91,36215`** e **Score privado `92,34624`** *(IoU público isolado não exibido separadamente pelo Kaggle, apenas o Score combinado)*.

## 6. Histórico de versões

- **`v1` — Baseline (encoder congelado, `lr=3e-4`, 15 épocas):** IoU treino `0.9473`, validação `0.9388`, Score local `95,68`. Boa generalização (`gap +0.0085`) e curvas estáveis (`std = 0.0020`).
- **`v2` — Descongelamento do encoder (`freeze_encoder=False`, `lr=1e-4`):** IoU treino subiu para `0.9545` (`+0.0072`) e os falsos positivos caíram (`367.383 → 344.437 px`), mas o gap dobrou (`+0.0163`), a *val loss* estagnou em `0.067` (vs. `0.051` na `v1`) e o IoU de validação recuou levemente para `0.9382` (`-0.0006`).

## 7. Diagnóstico

Comparando `v1` e `v2`, a `v1` convergiu de forma limpa (`loss` treino `0.194 → 0.041`, val `0.122 → 0.051`), enquanto liberar todo o encoder na `v2` provocou início de *overfitting* após a época 9 (treino alcançou `0.9610` na época 14 sem ganho na validação). Em ambas, o erro dominante são **falsos positivos** (`v1`: `367.383` FP vs. `309.432` FN; `v2`: `344.437` FP vs. `338.330` FN), manifestados como pequenos vazamentos para fileiras adjacentes em `spray-hops`. Por fonte, `grass-paths` superou levemente `spray-hops` (`v1`: `0.9448` vs. `0.9371`; `v2`: `0.9427` vs. `0.9368`). Não há cauda grave (`0,0%` < `0,5` e `0,6–0,7%` < `0,7`). A acurácia seria enganosa porque o baseline "tudo fundo" obtém `69,44%` de acurácia com IoU `0,0000`.

## 8. Limitações e o que faríamos com mais tempo

As limitações centrais são o uso isolado de `BCEWithLogitsLoss`, o *fine-tuning* com taxa de aprendizado única para encoder e decoder desde a época 1 e a baixa diversidade de *augmentation* geométrica. Com mais tempo, testaríamos **loss combinada `BCE + Dice`**, **taxa de aprendizado diferencial** (menor no encoder após aquecimento do decoder) e *augmentations* mais ricas (recorte/escala, leves rotações e variação de sombra/cor), mantendo $E = 1$ e $C = 1$.

## 9. Reprodutibilidade

Todas as execuções fixam `set_seed(42)` (PyTorch, NumPy e Python, com `cudnn.deterministic = True`) e `GroupShuffleSplit(..., random_state=42)`. Para treinar em GPU com internet, define-se `TRAIN = True` e `PRETRAINED = True`, salvando `best_model.pt`. Para submeter em CPU sem internet, anexa-se o arquivo de pesos como dataset privado, configura-se `TRAIN = False` (`PRETRAINED = False`) e `WEIGHTS_PATH` para o `best_model.pt`, rodando o notebook completo sem modificar o benchmark de latência.