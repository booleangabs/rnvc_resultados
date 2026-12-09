# Descrição Técnica — Crop Row Path Segmentation Challenge

## 1. Equipe e resumo da abordagem
* **Integrante:** Hailton de Melo Lima Neto (`hmln2@softex.cin.ufpe.br`)
* **Nome da equipe no Kaggle:** Hailton de Melo Lima Neto

A solução desenvolvida realiza a segmentação binária (`0` = fundo, `1` = caminho) de caminhos agrícolas em imagens RGB de resolução fixa $256 \times 256$ pixels, visando equilibrar precisão espacial, baixa latência em CPU e tamanho reduzido de pesos. Utilizamos uma arquitetura U-Net com encoder ResNet18 pré-treinado na ImageNet e decoder simétrico com conexões residuais (*skip connections*). Na versão final (`v1`), o encoder foi mantido congelado enquanto o decoder foi treinado por 15 épocas com decaimento cosseno da taxa de aprendizado, alcançando IoU de `0,9386` na validação, latência mediana de `138,2 ms` no teste, tamanho de `54,98 MiB` e Score público de `88,56512` no Kaggle.

## 2. Dados
O conjunto de treinamento contém `2.474` imagens distribuídas em `344` grupos de cena distintos, originárias de duas fontes: *spray-hops* (`1.652` imagens) e *grass-paths* (`822` imagens), enquanto o conjunto de teste reúne `842` imagens. Para evitar vazamento de dados entre quadros consecutivos ou cópias espelhadas de uma mesma cena, a divisão entre treino e validação foi feita por grupo utilizando `GroupShuffleSplit` (`test_size=0.2`, `random_state=42`), resultando em `1.940` imagens (`275` grupos) para treino e `534` imagens (`69` grupos) para validação.

No pré-processamento, as imagens são convertidas para ponto flutuante e normalizadas canal a canal com a média (`[0.485, 0.456, 0.406]`) e o desvio-padrão (`[0.229, 0.224, 0.225]`) da ImageNet. Durante o treinamento, aplicou-se *data augmentation* fotométrica apenas nas imagens (ajuste aleatório uniforme de contraste entre `0,75` e `1,25` e brilho entre `-25` e `+25`) e transformação geométrica pareada entre imagem e máscara por meio de espelhamento horizontal (*flip*) com probabilidade `p = 0,5`.

## 3. Modelo
O modelo segue a estrutura encoder-decoder `UNetResNet18`, com entrada RGB $(3, 256, 256)$ e saída de 1 canal de logits $(1, 256, 256)$. O encoder utiliza os cinco estágios iniciais de uma ResNet18 com pesos pré-treinados `IMAGENET1K_V1` (`stem`, `layer1`, `layer2`, `layer3` e `layer4`), gerando mapas de características nas escalas $H/2$ até $H/32$ (`64` a `512` canais). O decoder reconstrói a resolução espacial por meio de quatro blocos `UpBlock` — cada um composto por *upsampling* bilinear (fator 2), concatenação no eixo dos canais com o respectivo mapa do encoder e duas convoluções $3 \times 3$ seguidas de `BatchNorm2d` e `ReLU` — finalizando com *upsampling* bilinear de $H/2$ para $H$ e convolução $1 \times 1$.

Na configuração treinada, o encoder permaneceu congelado (`freeze_encoder=True`), mantendo os módulos do encoder em modo `eval()` para preservar as estatísticas das camadas `BatchNorm`. Dos `14,33 milhões` de parâmetros totais da rede, apenas `3,21 milhões` de parâmetros do decoder foram treináveis.

## 4. Treinamento
O treinamento empregou a função de perda `BCEWithLogitsLoss`, adequada para classificação binária pixel a pixel a partir de logits brutos, e o otimizador `AdamW` configurado exclusivamente sobre os parâmetros com `requires_grad=True`, com taxa de aprendizado inicial `lr=3e-4` e `weight_decay=1e-4`. O tamanho de lote (*batch size*) foi definido em `16` para treino e `32` para validação.

Utilizou-se o agendador `CosineAnnealingLR` (`T_max=15`) ao longo de `15` épocas, aliado a um mecanismo de *early stopping* (`patience=5`) monitorando o IoU acumulado na validação para salvar os pesos do melhor modelo (`best_model.pt`).

## 5. Resultados
Na avaliação sem *augmentation* e com limiar padrão `THRESHOLD = 0.5`, o melhor modelo (salvo na época `13`) obteve os seguintes indicadores:

| Conjunto | IoU | Dice | Precisão | Revocação | Acurácia |
|---|---|---|---|---|---|
| **Treino (eval, 500 imgs)** | `0,9455` | `0,9720` | `0,9707` | `0,9732` | `0,9838` |
| **Validação (534 imgs)** | `0,9386` | `0,9683` | `0,9656` | `0,9711` | `0,9806` |

Na varredura de sensibilidade ao limiar entre `0,10` e `0,90`, o ponto `0,50` obteve `0,9386` de IoU, muito próximo ao máximo da varredura em `0,45` (`0,9388`, ganho de `+0,0002`), mantendo-se `0,50` na submissão final. Na inferência em CPU (`4` threads, `batch = 1`), o modelo ocupou `54,98 MiB` (`C = 1,000`) e registrou latência mediana de `138,6 ms` na validação (`E = 1,000`, Score local estimado de `95,66`) e `138,2 ms` nas `842` imagens de teste. No leaderboard público do Kaggle, a submissão obteve Score público de `88,56512` (correspondente a um IoU público estimado de `0,8409`).

## 6. Histórico de versões
* **v1 (baseline com encoder congelado):** Treinamento do decoder da `UNetResNet18` por `15` épocas com `AdamW` (`lr=3e-4`, `weight_decay=1e-4`), `CosineAnnealingLR` e limiar `0,50`. Atingiu IoU de treino de `0,9455`, IoU de validação de `0,9386` e Score público de `88,56512` no Kaggle, demonstrando convergência estável e excelente eficiência computacional.

## 7. Diagnóstico
As curvas de aprendizado indicam um modelo bem ajustado, sem *underfitting* nem *overfitting* na validação interna: a perda de validação caiu de `0,127` para `0,052`, o melhor IoU de validação ocorreu na época `13` (`0,9386`) com desvio-padrão de apenas `0,0007` nas últimas cinco épocas, e o *gap* entre treino (`eval`) e validação ficou em `+0,0069`. A diferença entre o IoU de validação (`0,9386`) e o IoU público estimado no teste (`~0,8409`) reflete a mudança de domínio em cenas totalmente inéditas do conjunto de teste.

Na análise de erros da validação, os falsos positivos (`370.270` pixels) superaram ligeiramente os falsos negativos (`309.583` pixels), indicando leve tendência a expandir as bordas do caminho. O desempenho mostrou-se consistente entre as duas fontes do conjunto de dados (`0,9431` em *grass-paths* e `0,9373` em *spray-hops*), sem cauda significativa de falhas: `0,0%` das imagens tiveram IoU inferior a `0,5` e apenas `0,2%` ficaram abaixo de `0,7` (mediana de `0,9482` por imagem).

## 8. Limitações e melhorias futuras
A principal limitação da versão atual é manter o encoder ResNet18 congelado com pesos da ImageNet, restringindo a adaptação dos filtros convolucionais iniciais às variações de textura do solo, sombras e iluminação em cenas inéditas do conjunto de teste. Com mais tempo de experimentação, testaríamos: (a) descongelar o encoder (`freeze_encoder=False`) com taxa de aprendizado reduzida (`1e-4`) para ajuste fino completo sem alterar latência ou tamanho; (b) combinar `BCEWithLogitsLoss` com Dice Loss para penalizar diretamente falsos positivos nas bordas; e (c) incluir *augmentations* fotométricas adicionais (saturação e matiz) para reduzir a queda de generalização entre cenas.

## 9. Reprodutibilidade
A reprodutibilidade é garantida pela fixação determinística das sementes (`set_seed(42)` para Python, NumPy, PyTorch CPU/CUDA e `cudnn.deterministic = True`) e pela divisão fixa dos grupos (`GroupShuffleSplit` com `random_state=42`). Para reproduzir o treinamento, configura-se `TRAIN = True` e `PRETRAINED = True` em ambiente com GPU e acesso à internet para gerar `best_model.pt`. Para reproduzir a inferência e o `submission.csv` em CPU sem internet, define-se `TRAIN = False`, `PRETRAINED = False` e `WEIGHTS_PATH` apontando para o arquivo privado `best_model.pt` anexado ao notebook, mantendo `IMG_SIZE = 256`, `THRESHOLD = 0.5` e `torch.set_num_threads(4)`.