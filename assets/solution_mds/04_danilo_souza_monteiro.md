# Beyond the Masks — Relatório de Testes da Rede Neural

## Versão 1 (V1) — Implementação inicial: baseline com encoder congelado

A primeira versão do projeto consistiu na implementação dos dez exercícios (TODOs) disponibilizados no notebook-base da competição *Crop Row Path Segmentation Challenge*. O objetivo era desenvolver um modelo de segmentação semântica binária capaz de identificar, em imagens de plantações, a região livre entre as linhas de cultivo, classificando cada pixel como fundo (classe 0) ou caminho (classe 1).

Nesta etapa, não foram realizadas alterações estruturais relevantes na arquitetura original, nem experimentos adicionais de otimização. A proposta foi estabelecer uma implementação funcional de referência (*baseline*), completando os componentes de processamento de dados, arquitetura da rede neural, métricas e treinamento.

### 1. Preparação e processamento dos dados

O conjunto disponibilizado continha **2.474 imagens**, distribuídas em 344 grupos de cenas, provenientes de duas fontes: spray-hops (1.652 imagens) e grass-paths (822 imagens).

Foram implementadas as seguintes etapas:

- Conversão das máscaras de segmentação para tensores float32, com dimensão (1, H, W) e valores binários 0 e 1.
- Redimensionamento e normalização das imagens para resolução de 256 × 256 pixels, utilizando média e desvio-padrão da ImageNet.
- Data augmentation com alterações aleatórias de brilho e contraste e espelhamento horizontal com probabilidade de 50%. O espelhamento foi aplicado simultaneamente à imagem e à respectiva máscara, preservando o alinhamento espacial.
- Separação dos dados em treinamento e validação utilizando GroupShuffleSplit, reservando 20% dos grupos para validação. Isso evitou que imagens pertencentes à mesma cena aparecessem simultaneamente nos dois conjuntos.

A divisão resultou em 1.940 imagens para treinamento e 534 para validação.

### 2. Arquitetura da rede neural

Foi implementada uma arquitetura **U-Net com encoder ResNet18**, utilizando transferência de aprendizado (*transfer learning*).

A arquitetura foi organizada em duas partes:

- **Encoder (ResNet18):** responsável pela extração hierárquica de características das imagens. Seus pesos foram inicializados a partir do treinamento prévio na base ImageNet.
- **Decoder (U-Net):** responsável pela reconstrução progressiva da resolução espacial, utilizando blocos de convolução e conexões de atalho (*skip connections*) para recuperar informações espaciais perdidas durante a redução de resolução.

Os blocos do decoder realizam aumento de resolução por interpolação bilinear, concatenam os mapas de características correspondentes do encoder e aplicam duas convoluções com Batch Normalization e ReLU.

A camada final produz um único canal de logits, representando a probabilidade de cada pixel pertencer à classe caminho após aplicação da função sigmoide.

A rede possui aproximadamente **14,39 milhões de parâmetros**, dos quais 3,21 milhões são treináveis quando o encoder está congelado.

### 3. Estratégia de treinamento

A configuração inicial utilizou os seguintes parâmetros:

| Parâmetro | Configuração |
| --- | --- |
| Épocas máximas | 15 |
| Batch size | 16 |
| Otimizador | AdamW |
| Learning rate | 0,0003 |
| Weight decay | 0,0001 |
| Loss | BCEWithLogitsLoss |
| Encoder | Congelado |
| Scheduler | Cosine Annealing |
| Early stopping | Patience = 5 |
| Limiar de segmentação | 0,5 |

O encoder permaneceu congelado durante o treinamento, permitindo que apenas o decoder aprendesse a adaptar as características extraídas às imagens agrícolas.

A função de perda BCEWithLogitsLoss foi utilizada para realizar a classificação binária por pixel. O treinamento foi executado por retropropagação do erro (*backpropagation*), com atualização dos parâmetros treináveis pelo AdamW.

Também foi implementado um mecanismo de *early stopping*, que monitora o IoU de validação, salvando os pesos sempre que ocorre uma melhora e interrompendo o treinamento após cinco épocas consecutivas sem evolução.

### 4. Avaliação e métricas

A métrica principal da competição foi o **Intersection over Union (IoU)** da classe caminho, calculada a partir da acumulação global de verdadeiros positivos (TP), falsos positivos (FP) e falsos negativos (FN).

Também foram implementadas métricas complementares:

- **Dice:** similaridade entre as máscaras previstas e reais.
- **Precisão:** proporção das previsões positivas que estavam corretas.
- **Revocação (Recall):** proporção dos pixels de caminho efetivamente identificados.
- **Acurácia:** proporção total de pixels classificados corretamente.

A avaliação do modelo carregado apresentou os seguintes resultados:

> **IoU de validação: 0,9375**

| Métrica | Treinamento (eval) | Validação |
| --- | --- | --- |
| IoU | 0,9456 | 0,9375 |
| Dice | 0,9720 | 0,9678 |
| Precisão | 0,9710 | 0,9651 |
| Recall | 0,9731 | 0,9704 |
| Acurácia | 0,9838 | 0,9802 |

Limiar de classificação: 0,5.

A diferença de apenas 0,0081 entre o IoU de treinamento e validação indica boa capacidade de generalização, sem evidência expressiva de overfitting.

A análise de sensibilidade também mostrou que o limiar de 0,45 produziu IoU de 0,9378, uma melhora de apenas 0,0003 em relação ao limiar original de 0,5. Por isso, não havia justificativa significativa para modificar esse parâmetro nessa primeira versão.

O desempenho também foi consistente entre as duas fontes de dados: IoU de 0,9412 para grass-paths e 0,9365 para spray-hops.

### 5. Inferência e submissão

A etapa de inferência foi preparada para execução em CPU, sem necessidade de acesso à internet ou carregamento dos pesos pré-treinados da ImageNet.

O pipeline executava:

1. Carregamento da imagem.
2. Pré-processamento e normalização.
3. Inferência pela U-Net.
4. Aplicação da sigmoide e do limiar de 0,5.
5. Conversão da máscara binária para RLE (*Run-Length Encoding*).

O arquivo `submission.csv` continha as identificações das imagens, as máscaras codificadas em RLE, a latência individual e o tamanho do modelo.

Os resultados operacionais registrados foram:

| Indicador | Resultado |
| --- | --- |
| Imagens de teste processadas | 842 |
| Latência mediana no teste | 125,0 ms |
| Latência mediana na validação | 122,6 ms |
| Tamanho dos pesos | 54,98 MiB |
| Score local estimado | 95,58 |

O modelo ficou abaixo dos limites de referência da competição, tanto em latência (250 ms) quanto em tamanho (100 MiB), atingindo pontuação máxima nesses dois componentes da estimativa local.

### 6. Síntese técnica da V1

**Caracterização da versão:** baseline funcional.

A primeira versão estabeleceu uma solução completa de segmentação semântica utilizando U-Net com encoder ResNet18 pré-treinado e congelado. Foram implementados os dez exercícios do notebook-base, mantendo a arquitetura, a estratégia de treinamento e os hiperparâmetros originalmente propostos.

**Principais características:**

- Transfer learning com encoder congelado.
- Decoder treinável com conexões de atalho.
- Data augmentation geométrico e fotométrico.
- Loss binária BCEWithLogitsLoss.
- Otimizador AdamW.
- Early stopping e scheduler cosseno.
- Inferência otimizada para execução em CPU.

**Registro na tabela de versões:**

| Versão | O que mudou | Hiperparâmetros | IoU treino | IoU val. |
| --- | --- | --- | --- | --- |
| V1 | Baseline: implementação dos 10 TODOs | LR 3e-4; 15 épocas; encoder congelado | 0,9456 | 0,9375 |

---

## V2 — Fine-tuning do encoder ResNet18

A segunda versão testa uma alteração específica em relação à V1: **liberar o encoder pré-treinado para treinamento**, em vez de manter seus pesos congelados. A arquitetura U-Net com ResNet18 foi preservada; a mudança está na estratégia de transferência de aprendizado.

A configuração passou a usar `lr=1e-4`, até 25 épocas, batch size 16, `freeze_encoder=False` e paciência 7 no early stopping. Com isso, o número de parâmetros treináveis aumentou de aproximadamente 3,21 milhões para 14,39 milhões.

Os resultados registrados foram:

| Métrica | Treino (eval) | Validação |
| --- | --- | --- |
| IoU | 0,9651 | 0,9381 |
| Dice | 0,9822 | 0,9680 |
| Precisão | 0,9805 | 0,9676 |
| Revocação | 0,9839 | 0,9685 |
| Acurácia | 0,9897 | 0,9805 |

O gap de IoU foi de **0,0270**, maior que o gap de aproximadamente 0,0076 registrado na V1. A liberação do encoder elevou o desempenho no conjunto de treino, mas não trouxe ganho na validação: o IoU caiu de 0,9387 para 0,9381. Isso aponta para uma piora da generalização, compatível com o diagnóstico de overfitting registrado no notebook.

### Diagnóstico das métricas

As métricas de validação contam uma história consistente: IoU de 0,9381 e Dice de 0,9680 indicam boa sobreposição entre as máscaras previstas e reais. Precisão (0,9676) e revocação (0,9685) também são próximas, com ligeiro predomínio de falsos positivos: 346.672 pixels, contra 337.305 falsos negativos.

A acurácia de 0,9805, isoladamente, não seria suficiente para avaliar o modelo. Como o fundo representa a maior parte dos pixels, o baseline que prevê tudo como fundo já alcançaria acurácia de 0,6944, apesar de ter IoU igual a zero.

### Análise de sensibilidade

- **Limiar:** 0,40 produziu IoU de 0,9387, contra 0,9381 com o limiar 0,50. A diferença de 0,0006 é muito pequena para justificar uma alteração.
- **Fontes:** grass-paths alcançou IoU de 0,9435 e spray-hops, 0,9365. Há uma diferença de 0,007, mas não uma disparidade expressiva.
- **Distribuição por imagem:** a média foi 0,9385 e a mediana, 0,9495. Apenas 0,6% das imagens ficaram abaixo de IoU 0,70, e nenhuma ficou abaixo de 0,50.

### Inferência e submissão

O modelo manteve o tamanho de 54,98 MiB e apresentou latência mediana de 122,0 ms na validação, em CPU. Ambos os indicadores ficaram dentro dos limites da competição: 250 ms e 100 MiB. O score local estimado foi **95,62**.

A submissão foi gerada para 842 imagens de teste, com latência mediana de 121,8 ms. O arquivo `submission.csv` foi produzido com as colunas exigidas (`id`, `rle`, `latency_ms` e `model_size_mb`) e passou pelas verificações de formato descritas no notebook. O score 95,62 é uma estimativa local, não o resultado oficial do leaderboard.

### Registro consolidado das versões

| Versão | Alteração | IoU treino | IoU validação | Gap |
| --- | --- | --- | --- | --- |
| V1 | Baseline, encoder congelado | 0,9463 | 0,9387 | 0,0076 |
| V2 | Fine-tuning do encoder ResNet18 | 0,9651 | 0,9381 | 0,0270 |
| V3 | BCE + Dice Loss, encoder congelado (proposta) | — | — | — |

---

## V3 — Loss combinada BCE + Dice

A V3 introduz a primeira alteração na função de perda do projeto. A ideia foi combinar a BCE, que avalia a classificação de cada pixel, com a Dice Loss, que considera diretamente a sobreposição entre a máscara prevista e a máscara real.

O resultado foi o melhor IoU de validação registrado até agora: **0,9401**, uma melhora pequena, mas consistente, em relação às versões anteriores.

### 1. Alteração experimental

| Aspecto | V1 | V2 | V3 |
| --- | --- | --- | --- |
| Arquitetura | U-Net + ResNet18 | U-Net + ResNet18 | U-Net + ResNet18 |
| Encoder | Congelado | Liberado | Pretendido: congelado |
| Loss | BCE | BCE | BCE + Dice |
| Learning rate | 3e-4 | 1e-4 | 3e-4 |
| Épocas máximas | 15 | 25 | 15 |
| Batch size | 16 | 16 | 16 |
| Early stopping | 5 | 7 | 5 |
| Pesos BCE/Dice | — | — | 0,5 / 0,5 |

**Hipótese:** a BCE trata a segmentação como classificação binária pixel a pixel, enquanto a Dice Loss introduz um objetivo diretamente relacionado à sobreposição entre as regiões. A combinação poderia melhorar a qualidade das máscaras sem alterar a arquitetura ou aumentar significativamente o custo de inferência.

### 2. Implementação da loss

A V3 implementa uma classe `BCEDiceLoss`, composta por:

- **BCEWithLogitsLoss:** calcula a perda de classificação binária diretamente sobre os logits.
- **Dice Loss:** aplica sigmoid aos logits, calcula a interseção entre probabilidades e máscaras reais e utiliza a fórmula suavizada da métrica Dice.

A combinação é:

$$L = 0{,}5\,L_{BCE} + 0{,}5\,L_{Dice}$$

O otimizador continua sendo AdamW, com `lr=3e-4` e `weight_decay=1e-4`. O restante da arquitetura U-Net com encoder ResNet18 foi preservado.

### 3. Resultados

> **IoU de validação — V3: 0,9401**
> Melhor resultado entre as três versões documentadas.

| Métrica | Treino (eval) | Validação |
| --- | --- | --- |
| IoU | 0,9568 | 0,9401 |
| Dice | 0,9779 | 0,9691 |
| Precisão | 0,9759 | 0,9667 |
| Recall | 0,9800 | 0,9715 |
| Acurácia | 0,9872 | 0,9811 |

**Gap de IoU:** 0,0168.

O modelo apresenta comportamento razoável, com leve indício de overfitting, mas sem deterioração expressiva da validação. O melhor IoU ocorreu na época 13, com 0,9401; na época 15, o resultado caiu ligeiramente para 0,9389.

O erro dominante foi o falso positivo: 357.802 pixels, contra 304.657 falsos negativos. Isso indica que o modelo ainda tende um pouco mais a marcar caminho onde não existe do que a deixar de reconhecer caminho.

A acurácia não deve ser interpretada isoladamente. A baseline que prevê todos os pixels como fundo já alcança 69,44% de acurácia, embora seu IoU seja zero.

### 4. Sensibilidade e generalização

- **Limiar:** 0,40 produziu IoU de 0,9403, apenas 0,0002 acima do limiar padrão de 0,50. A diferença é desprezível.
- **Por fonte:** grass-paths obteve IoU de 0,9436 e spray-hops, 0,9390. O desempenho permaneceu semelhante entre as duas fontes.
- **Por imagem:** média de IoU 0,9412 e mediana 0,9503. Apenas 0,6% das imagens ficaram abaixo de 0,70, e nenhuma ficou abaixo de 0,50.

Esses resultados sugerem que a melhora não veio de uma fonte específica nem de uma pequena quantidade de imagens excepcionalmente fáceis.

### 5. Desempenho de inferência

| Indicador | V3 |
| --- | --- |
| IoU medido no benchmark de validação | 0,9401 |
| Latência mediana na validação | 134,2 ms |
| Latência mediana no teste | 133,4 ms |
| Tamanho dos pesos | 54,98 MiB |
| Score local estimado | 95,77 |
| Imagens de teste | 842 |

O modelo permaneceu abaixo dos limites de 250 ms e 100 MiB. Como a alteração na loss afeta o treinamento, e não a arquitetura de inferência, não era esperado um aumento significativo no tamanho do modelo. A latência observada, entretanto, foi superior à registrada nas versões anteriores.

O score local estimado de 95,77 supera os 95,62 da V2 e os 95,58 da V1, conforme os registros anteriores. Isso ainda não representa a pontuação oficial do leaderboard.

### 6. Comparação histórica

| Versão | Alteração | IoU treino | IoU validação | Gap |
| --- | --- | --- | --- | --- |
| V1 | Baseline, encoder congelado | 0,9463* | 0,9387* | 0,0077* |
| V2 | Fine-tuning do encoder | 0,9651 | 0,9381 | 0,0270 |
| V3 | BCE + Dice Loss | 0,9568 | **0,9401** | 0,0168 |

\* Valores da tabela comparativa do notebook V3. A execução original da V1 também registrou valores ligeiramente diferentes (0,9456 e 0,9375). A divergência precisa ser reconciliada antes de consolidar os resultados finais.

A evolução experimental aponta para três observações:

1. O fine-tuning da ResNet18 aumentou o desempenho no treino, mas não melhorou a validação. O gap maior indicou maior propensão ao overfitting.
2. A V3 recuperou a estratégia de encoder congelado como proposta experimental e modificou a loss. O resultado foi o melhor IoU de validação até então.
3. A melhora da V3 sobre a V1 foi de 0,0014 em IoU, ou 0,14 ponto percentual. É um ganho modesto, mas positivo.

### 7. Pontos de atenção na documentação da V3

Há algumas inconsistências no notebook que precisam ser preservadas como ressalvas, em vez de tratadas como detalhes irrelevantes:

- **Congelamento do encoder:** a tabela de versões informa `freeze_encoder=True`, mas o dicionário `CFG` contém `freeze_encoder=False`. A execução exibiu 14,39 milhões de parâmetros treináveis, o que confirma que o encoder foi configurado como liberado nessa execução. Portanto, não é possível afirmar com segurança que o checkpoint avaliado foi treinado com encoder congelado.
- **Treinamento:** `TRAIN=False`. O notebook carregou os pesos salvos em `crop-row-model-weights-v3/best_model (2).pt`; as métricas apresentadas são de avaliação desse checkpoint. Não há histórico de treinamento nesta execução para confirmar independentemente as curvas e a configuração efetiva usada quando os pesos foram produzidos.
- **Loss durante a avaliação:** com `TRAIN=False`, o notebook atribui `BCEWithLogitsLoss` a `loss_fn`, mas as métricas de segmentação são calculadas separadamente. Isso não invalida os valores de IoU e Dice apresentados; apenas significa que a avaliação não recalcula a loss combinada.
- **Latência:** o texto do diagnóstico menciona 155,6 ms, mas o benchmark efetivamente executado registrou 134,2 ms na validação e 133,4 ms no teste. Para a comparação, devem ser utilizados os valores medidos pelo benchmark.
- **Identificação e leaderboard:** o nome da equipe e o IoU público continuam sem preenchimento.

### 8. Conclusão e próximo experimento

A V3 representa um avanço pequeno, mas positivo, sobre a baseline. A combinação BCE + Dice apresentou o melhor resultado de validação até agora, sem mudanças arquiteturais ou aumento relevante no tamanho dos pesos.

O próximo passo mais coerente é resolver a inconsistência do congelamento do encoder e realizar um experimento controlado: **encoder congelado, BCE + Dice, `lr=3e-4`, 15 épocas e `patience` 5**. Assim será possível verificar se o ganho observado decorre efetivamente da loss combinada, sem a variável adicional do fine-tuning.
