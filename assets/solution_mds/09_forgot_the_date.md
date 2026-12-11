# Descrição técnica — Crop Row Path Segmentation Challenge

## 1. Equipe e resumo da abordagem

**Equipe no Kaggle:** Forgot the date. **Integrante:** Lucas Tenorio Ferraz (ltf.softex.cin.ufpe.br).

Resolvemos a segmentação binária de caminhos entre linhas de plantação (imagens 256×256) com uma U-Net cujo encoder é uma ResNet18 pré-treinada na ImageNet e mantida congelada. Apenas o decoder foi treinado (3,21 M de 14,39 M de parâmetros), com BCE e AdamW. A validação foi separada por grupo de cena, para evitar vazamento. O melhor modelo (versão v1) atingiu IoU de validação de 0,9386, com latência mediana de cerca de 136 ms em CPU e 54,97 MiB.

## 2. Dados

O `train.csv` tem 2.474 imagens em 344 grupos de cena, de duas fontes: spray-hops (1.652) e grass-paths (822). Usamos `GroupShuffleSplit` (20% dos grupos, `random_state=42`): 1.940 imagens/275 grupos no treino e 534 imagens/69 grupos na validação, sem grupo compartilhado. Os caminhos ocupam 29,2% dos pixels no treino.

- **Augmentation (só no treino):** contraste aleatório em [0,75; 1,25] e brilho em [−25; +25], aplicados só à imagem; flip horizontal pareado (imagem e máscara) com p = 0,5.
- **Pré-processamento:** divisão por 255 e normalização com média/desvio da ImageNet. Sem redimensionamento (entrada 256×256).

## 3. Modelo

U-Net com encoder ResNet18 (pesos ImageNet `IMAGENET1K_V1`): stem, `layer1` a `layer4`. O decoder tem quatro `UpBlock`s (upsample bilinear ×2, concatenação com o skip e dupla convolução 3×3 com BatchNorm e ReLU), seguidos de cabeça com upsample bilinear e convolução 1×1 que gera 1 canal de logits. O encoder fica congelado, inclusive com BatchNorm em modo `eval`. Total: 14,39 M de parâmetros, dos quais 3,21 M treináveis.

## 4. Treinamento

- **Loss:** `BCEWithLogitsLoss`.
- **Otimizador:** AdamW, `lr=3e-4`, `weight_decay=1e-4`, só sobre parâmetros treináveis.
- **Batch:** 16 (`drop_last`); 15 épocas no máximo.
- **Scheduler:** `CosineAnnealingLR`, `T_max=15`.
- **Early stopping:** patience 5, sobre o IoU de validação; guarda o melhor modelo e o recarrega ao final.
- **Semente:** 42.

## 5. Resultados (validação, limiar 0,5)

| Conjunto | IoU | Dice | Precisão | Revocação |
|---|---|---|---|---|
| Treino (eval, 500 imagens, sem augmentation) | 0,9455 | 0,9720 | 0,9704 | 0,9736 |
| Validação | 0,9386 | 0,9683 | 0,9656 | 0,9711 |

- **Limiar:** 0,5. Na varredura, 0,45 daria IoU 0,9389 (+0,0003), ganho desprezível.
- **Latência (CPU, 4 threads, batch 1):** mediana de 136,5 ms na validação e 135,9 ms no teste.
- **Tamanho:** 54,97 MiB (FP32).
- **IoU público no Kaggle:** metodo de pegar o IoU desconhecido.

## 6. Histórico de versões

| Versão | Mudança | Efeito |
|---|---|---|
| v1 | Baseline com encoder congelado, `lr=3e-4`, 15 épocas | IoU treino 0,9455 / validação 0,9386; IoU público não informado |
| v2 | Correção de um erro que impedia a execução de algumas células; mesmos hiperparâmetros | não informado |
| v3 a v6 | não informado | não informado |

## 7. Diagnóstico

- **Curvas:** o notebook final foi rodado com `TRAIN=False`, então o histórico não está nele. A análise da equipe aponta início razoável e possível overfitting a partir da época 8, com gap treino−validação pequeno (< 2%) na maior parte do tempo. Gap final em modo eval: +0,0069 (0,9455 − 0,9386). Não há sinal de underfitting, pois o IoU é alto nos dois conjuntos.
- **Erro dominante:** falsos positivos (FP = 369.545 px; FN = 309.591 px), coerente com a precisão (0,9656) ligeiramente abaixo da revocação (0,9711).
- **Por fonte:** grass-paths 0,9429 (170 imagens) e spray-hops 0,9374 (364), diferença menor que 0,01.
- **Por imagem:** média 0,9382, mediana 0,9483; 0,0% das imagens com IoU < 0,5 e 0,4% com IoU < 0,7, ou seja, sem cauda relevante.
- **Acurácia:** 0,9806 na validação, mas a baseline "tudo fundo" já teria 0,6944, por isso a acurácia é enganosa aqui.

## 8. Limitações e próximos passos

O modelo de 54,97 MiB e ~136 ms foi o único com métricas registradas, e sua latência foi medida no ambiente de execução do notebook. Com mais tempo, a equipe testaria um encoder pré-treinado diferente, buscando melhor desempenho. O custo em latência e tamanho dependeria do encoder escolhido (não informado). Outras alavancas, como descongelar o encoder, não foram testadas (não informado).

## 9. Reprodutibilidade

1. **Treino (GPU, internet ligada):** `TRAIN = True`, `CFG` conforme a seção 4, semente 42 (`set_seed`) e split `GroupShuffleSplit(random_state=42)`. Os pesos ImageNet são baixados e o melhor modelo é salvo em `best_model.pt`.
2. **Pesos:** `best_model.pt` publicado como Dataset do Kaggle (`weights-one`).
3. **Inferência (CPU, internet desligada):** `TRAIN = False`, `WEIGHTS_PATH` apontando para o dataset, `torch.set_num_threads(4)`; rodar o notebook inteiro gera `submission.csv`.

---

## Dúvidas a resolver




