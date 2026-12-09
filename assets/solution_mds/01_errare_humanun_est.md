# Descrição Técnica — Crop Row Path Segmentation Challenge

## 1. Equipe e resumo da abordagem

- **Equipe (Kaggle):** *Errare Humanum Est* | **Integrante:** Thiago Jorge Lins da Hora (`tjlh@softex.cin.ufpe.br`; matrícula/2º integrante: não informado)
- **Melhor submissão (`100 ms / 50 MiB`):** `v9` — Score público **`95,81352`** (IoU `≈ 0,9407`, `83,0 ms` na submissão; `64,9 ms` nesta execução, **`28,90 MiB`**); 2ª seleção: `v8` (`95,73694`, `52,7 ms`, `14,79 MiB`).

A solução final (**`v9`**) é uma U-Net **Fast-Lite** com **EfficientNet-B2** treinada por **destilação multi-família 8-vistas** (4 arquiteturas × *flip* horizontal) em um único modelo de **`28,90 MiB`**. O decoder combina blocos *depthwise-separable*, `PPM 1×1 + CoordConv`, `scSE` e *skip* `256×256`. Na CPU, usa fusão `Conv+BN` + NHWC e pós-processamento `<250 px`, alcançando **Val IoU `0,9432`**, **`64,9 ms`** no teste (`E = C = 1,000`) e **Score local `95,99`**.

## 2. Dados

O treino soma **2.474 imagens** `256×256` em **344 grupos de cena** (`spray-hops`: 1.652; `grass-paths`: 822), com **29,2%** de pixels de caminho e **70,8%** de fundo. Usou-se `GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)` sem vazamento de cena: **1.940 imagens (275 grupos)** em treino e **534 imagens (69 grupos: 364 `spray-hops`, 170 `grass-paths`)** em validação.

No pré-processamento, imagens RGB (`uint8`) viram `float32` normalizadas com estatísticas ImageNet (`MEAN = [0.485, 0.456, 0.406]`, `STD = [0.229, 0.224, 0.225]`) em `(3, 256, 256)` e máscaras em `(1, 256, 256)`. A *augmentation* pareada aplica brilho/contraste, saturação (`0,70–1,30×`), balanço RGB (`0,90–1,10×`), sombra projetada (`p = 0,35`), ruído (`p = 0,20`), *flip* horizontal (`p = 0,5`) e passe único `PIL.Image.AFFINE` (`p = 0,75`: rotação `±10°`, zoom `1,0–1,25×`, *shift* sem borda preta; bilinear/vizinho mais próximo).

## 3. Modelo

A `UNetResNet18` (`v9`) usa o encoder **EfficientNet-B2** (`IMAGENET1K_V1`, 5 estágios `16, 24, 48, 120, 352`) totalmente **descongelado** (`freeze_encoder = False`). No gargalo (`8×8`), um **PPM 1×1** (poolings `1, 2, 4`) + **CoordConv** `(y, x)` projeta 144 canais. O decoder Fast-Lite usa `UpBlock`s *depthwise-separable* (`1×1 + DW3×3 + 1×1`) nos canais `(160, 96, 56, 28)` com **scSE**, *skip* `256×256` (`raw_stem` `5→8` ch RGB+Coord) e cabeças auxiliares (`aux1`, `aux2`) só no treino.

Em `.eval()` na CPU, um cache `_fast` fora do `state_dict` aplica `fuse_conv_bn_eval` e `channels_last` (NHWC). Em `predict_mask`, `binary_fill_holes` + remoção de ilhas `< 250 px` (mantendo a maior componente) limpa a máscara. Total: **7,45M parâmetros** (`0,25M` se congelado; **`28,90 MiB`**).

## 4. Treinamento

O treino ocorre em dois estágios em `train_df`: (1) 4 professores `_TeacherFastUNet` com `SegLoss` (`BoundaryBCE ±2 px` `3×` + `Soft IoU`, `iou_weight = 1,0`, `boundary_weight = 2,0`): `efficientnet_b2` (`0,9430`), `regnet_y_800mf` (`0,9427`), `efficientnet_b0` (`0,9415`), `mobilenet_v3_large` (`0,9416`); (2) destilação das 8 vistas (4 professores × *flip*) no estudante (`student_seed = 142`) via `0,50·SegLoss + 0,50·(τ²·SoftBCE + SoftIoU)` (`τ = 2,0`, auxiliar `0,2`). Usou-se **AdamW** (`lr = 3,5e-4`, encoder `0,25×`, `wd = 1e-4` em `>= 2D`), *warmup* (`3` ép.) + cosseno (`45` ép.), `batch_size = 16`, `AMP`, `ModelEMA(0,995)` e `EarlyStopper(patience = 12)`.

## 5. Resultados

| Conjunto (execução final) | IoU | Dice | Precisão | Revocação | Acurácia |
|---|---|---|---|---|---|
| Treino (eval, 500 imgs) | 0,9577 | 0,9784 | 0,9763 | 0,9805 | 0,9875 |
| Validação (`0,50`, pós-proc) | **0,9432** | **0,9708** | **0,9672** | **0,9744** | **0,9821** |
| Tudo fundo | 0,0000 | 0,0000 | — | 0,0000 | 0,6944 |
| Tudo caminho | 0,3056 | 0,4682 | 0,3056 | 1,0000 | 0,3056 |

O limiar **`0,50`** foi mantido (`0,9426` vs `0,9427` em `0,45`, `+0,0000`). Em CPU (`4` threads, `batch = 1`, limites `100 ms / 50 MiB`): **`28,90 MiB`** (`C = 1,000`), **`65,3 ms`** (val) e **`64,9 ms`** (teste, `842` imgs, `E = 1,000`), **Score local `95,99`**. No público (`100/50`), a `v9` anterior marcou **`95,81352`** (`83,0 ms`); o Score público deste novo checkpoint (`0,9432`, `64,9 ms`) é não informado.

## 6. Histórico de versões

Os limites mudaram de `250 ms / 100 MiB` para **`100 ms / 50 MiB`**; **`v1`–`v6` não foram reexecutadas** e **apenas `v7`, `v8` e `v9` foram avaliadas em `100/50`**:

- **v1 (`250/100`):** ResNet18 congelado, BCE, 15 ép. → val `0,9388`, `162,4 ms`, `54,98 MiB`, púb. `95,53221`.
- **v2 (`250/100`):** fine-tuning + *warmup* + AMP → val `0,9394`, gap `+0,0306`, púb. `95,54736`.
- **v3 (`250/100`):** `SegLoss` → val `0,9400`, gap `+0,0244`, FP `-32,4k px`, púb. `95,57015`.
- **v4 (`250/100`):** aug. agrícola → val `0,9413`, gap `+0,0151`, púb. `95,69886`.
- **v5 (`250/100`):** `arch_plus` + EMA (`52,36 MiB`, `134,5 ms`) → val `0,9413`, púb. `95,53904`.
- **v6 (`250/100`, descartada):** `RegNetY-1.6GF` (`50,70 MiB`, `146,9 ms`) → val `0,9407`, púb. `95,75271`.
- **v7:** `EfficientNet-B2` + `arch_plus` (`35,71 MiB`) → val `0,9423`; `95,82752` (`250/100`, `113,1 ms`), **`92,67336`** em **`100/50`** (`118,5 ms`, `E = 0,842`).
- **v8 (`100/50`, 2ª final):** `EfficientNet-B0` Fast-Lite (`14,79 MiB`, `52,7 ms`) → val `0,9434`, púb. **`95,73694`**.
- **v9 (`100/50`, vencedora):** `EfficientNet-B2` Fast-Lite KD 8-vistas (`28,90 MiB`) → val **`0,9432`** (`64,9 ms`), púb. **`95,81352`** (`83,0 ms`).

## 7. Diagnóstico

As curvas da `v9` mostram convergência estável (sem *underfitting* nem *overfitting* severo): loss de treino `2,932 → 0,598`, validação `1,394 → 0,186` (mínimo `0,184` na época 28), melhor Val IoU na **época 40 (`0,9432`)**, oscilação final `0,0003`, **zero alertas** e gap *eval* **`+0,0145`**. O erro dominante é **falso positivo** (`FP = 353.477 px` vs `FN = 274.009 px`). O desempenho entre fontes é próximo (**`grass-paths = 0,9466`**, **`spray-hops = 0,9415`**), média por imagem `0,9420`, mediana `0,9518`, `0,0% < 0,5` e `0,2% < 0,7`.

## 8. Limitações e o que faríamos com mais tempo

O treino em dois estágios consome mais tempo em GPU e persistem leve excesso de falsos positivos nas bordas e diferença entre `grass-paths` e `spray-hops`. Com mais tempo, testaríamos destilação com validação cruzada multi-fold, refinamento de bordas e submissão deste checkpoint `0,9432` em CPU offline no Kaggle.

## 9. Reprodutibilidade

Fixa-se `set_seed(42)` com `cudnn.deterministic = True` (professores `42, 42, 1042, 2042`; estudante `142`). Em GPU com internet (`TRAIN = True`, `PRETRAINED = True`), o notebook treina os dois estágios, salva `best_model.pt` (`28,90 MiB`) e remove pesos temporários. Na submissão offline em CPU (`TRAIN = False`, `PRETRAINED = False`, `WEIGHTS_PATH`), roda tudo sem alterar o benchmark até gerar `submission.csv` (`842` linhas).