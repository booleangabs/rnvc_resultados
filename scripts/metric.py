"""
Crop Row Path Segmentation Challenge - métrica oficial (Score combinado).

Quem mantém a métrica: leia esta seção. Quem participa: leia a docstring de `score`.

FORMATO DOS ARQUIVOS
--------------------
solution.csv (privado)  : id, rle, latency_ms, model_size_mb, Usage
submission.csv          : id, rle, latency_ms, model_size_mb

- `rle`: máscara binária 256x256 (varredura por linhas) codificada em pares "valor comprimento"
  separados por espaço. Ex.: "0 40000 1 25536" = 40000 pixels de fundo (0) seguidos de 25536 de caminho (1).
- `latency_ms`: latência (ms) da imagem daquela linha, medida pelo notebook do participante
  (pré-processamento + modelo + pós-processamento, CPU, batch=1, 4 threads).
- `model_size_mb`: tamanho do arquivo de pesos em MiB (igual em todas as linhas).
- Em solution.csv, `latency_ms` e `model_size_mb` são apenas preenchimento (0.0) e são ignorados.

CLASSES: 0 fundo (background) | 1 caminho (path)
- Não existe classe `void`: todos os pixels do ground truth entram na avaliação.
- A qualidade é o IoU da classe `path` (IoU do primeiro plano), acumulado sobre TODOS os pixels do
  conjunto avaliado (e não imagem a imagem). O IoU do fundo NÃO entra: ele é inflado pela classe
  majoritária e esconderia justamente o que queremos medir.

SCORE FINAL
-----------
G     = IoU(path)                     = TP / (TP + FP + FN)
E     = min(1, T_LIMIT_MS / T)        T = mediana de `latency_ms` das linhas avaliadas
C     = min(1, M_LIMIT_MB / M)        M = mediana de `model_size_mb`
Score = 100 * G^0.7 * E^0.2 * C^0.1

CALIBRAÇÃO (revisar antes de publicar)
--------------------------------------
T_LIMIT_MS e M_LIMIT_MB são escolhas do host. Rode o notebook gabarito no Kaggle (CPU, 4 threads) e
ajuste para que o baseline ocupe cerca de 30-60% do orçamento de latência. Os valores abaixo são
provisórios.

LIMITAÇÃO CONHECIDA
-------------------
A métrica não consegue medir latência nem tamanho por conta própria: ela lê o que o notebook
reporta. Por isso: (1) exija submissão por notebook no Kaggle (CPU, sem internet) quando possível;
(2) audite o notebook dos primeiros colocados; (3) `MIN_PLAUSIBLE_LATENCY_MS` barra valores absurdos.
Para o ranking "Performance" (só IoU) use `compute_metrics(...)["iou"]` fora do Kaggle.
"""

import numpy as np
import pandas as pd
import pandas.api.types

# ----------------------------------------------------------------------------
# Configuração (altere aqui e republique a métrica)
# ----------------------------------------------------------------------------
IMG_SIZE = 256
N_CLASSES = 2
BACKGROUND, PATH = 0, 1
CLASS_NAMES = ["background", "path"]

EXP_G, EXP_E, EXP_C = 0.70, 0.20, 0.10
T_LIMIT_MS = 100.0          # provisório: calibrar com o gabarito no Kaggle
M_LIMIT_MB = 50.0
MIN_PLAUSIBLE_LATENCY_MS = 1.0
MIN_PLAUSIBLE_SIZE_MB = 0.01


class ParticipantVisibleError(Exception):
    # Apenas erros desta classe são mostrados aos participantes.
    pass


def _encode_rle(label_map: np.ndarray) -> str:
    """Codifica um mapa de rótulos 2D em pares 'valor comprimento' (varredura por linhas).

    >>> _encode_rle(np.array([[1, 1], [0, 0]]))
    '1 2 0 2'
    """
    flat = np.asarray(label_map).reshape(-1)
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [flat.size]])
    return " ".join(f"{int(flat[s])} {int(e - s)}" for s, e in zip(starts, ends))


def _decode_rle(rle: str, size: int = IMG_SIZE) -> np.ndarray:
    """Decodifica o RLE de volta para um mapa (size, size) de uint8.

    >>> _decode_rle('1 2 0 2', size=2).tolist()
    [[1, 1], [0, 0]]
    """
    if not isinstance(rle, str) or not rle.strip():
        raise ParticipantVisibleError("RLE vazio ou não é texto.")
    tokens = rle.split()
    if len(tokens) % 2 != 0:
        raise ParticipantVisibleError("RLE malformado: esperado um número par de inteiros (valor, comprimento).")
    try:
        nums = np.array(tokens, dtype=np.int64)
    except ValueError:
        raise ParticipantVisibleError("RLE malformado: encontrei tokens que não são inteiros.")
    values, lengths = nums[0::2], nums[1::2]
    if (lengths <= 0).any():
        raise ParticipantVisibleError("RLE malformado: comprimentos devem ser positivos.")
    if lengths.sum() != size * size:
        raise ParticipantVisibleError(
            f"RLE decodifica para {int(lengths.sum())} pixels, mas a máscara deve ter {size * size} ({size}x{size})."
        )
    if (values < 0).any() or (values >= N_CLASSES).any():
        raise ParticipantVisibleError(f"RLE contém valores fora de 0..{N_CLASSES - 1} (0 = fundo, 1 = caminho).")
    return np.repeat(values, lengths).astype(np.uint8).reshape(size, size)


def _pixel_counts(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Contagens [TP, FP, FN, TN] da classe `path` (todos os pixels contam; não há void)."""
    g, p = gt == PATH, pred == PATH
    tp = int(np.sum(g & p))
    fp = int(np.sum(~g & p))
    fn = int(np.sum(g & ~p))
    tn = int(np.sum(~g & ~p))
    return np.array([tp, fp, fn, tn], dtype=np.int64)


def compute_metrics(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    row_id_column_name: str,
    t_limit_ms: float = T_LIMIT_MS,
    m_limit_mb: float = M_LIMIT_MB,
) -> dict:
    """Calcula todos os componentes. Útil para o host montar os dois leaderboards."""
    solution = solution.copy()
    submission = submission.copy()

    # --- validações visíveis ao participante --------------------------------
    required = [row_id_column_name, "rle", "latency_ms", "model_size_mb"]
    for col in required:
        if col not in submission.columns:
            raise ParticipantVisibleError(f"A submissão precisa da coluna '{col}'.")
    if submission[row_id_column_name].duplicated().any():
        raise ParticipantVisibleError("A submissão tem ids duplicados.")
    missing = set(solution[row_id_column_name]) - set(submission[row_id_column_name])
    if missing:
        raise ParticipantVisibleError(f"Faltam {len(missing)} ids na submissão (ex.: {sorted(missing)[:3]}).")

    solution = solution.set_index(row_id_column_name)
    submission = submission.set_index(row_id_column_name).loc[solution.index]

    for col in ["latency_ms", "model_size_mb"]:
        if not pandas.api.types.is_numeric_dtype(submission[col]):
            raise ParticipantVisibleError(f"A coluna '{col}' deve ser numérica.")
        if not np.isfinite(submission[col].to_numpy(dtype=float)).all():
            raise ParticipantVisibleError(f"A coluna '{col}' contém valores não finitos.")

    latency_ms = float(np.median(submission["latency_ms"].to_numpy(dtype=float)))
    model_size_mb = float(np.median(submission["model_size_mb"].to_numpy(dtype=float)))
    if latency_ms < MIN_PLAUSIBLE_LATENCY_MS:
        raise ParticipantVisibleError(
            f"latency_ms mediana = {latency_ms:.3f} ms é implausível para CPU. Use o benchmark do notebook base."
        )
    if model_size_mb < MIN_PLAUSIBLE_SIZE_MB:
        raise ParticipantVisibleError("model_size_mb é implausível. Reporte o tamanho do arquivo de pesos em MiB.")

    # --- qualidade de segmentação (contagens acumuladas sobre o conjunto todo) ---
    counts = np.zeros(4, dtype=np.int64)
    for image_id in solution.index:
        gt = _decode_rle(solution.at[image_id, "rle"])
        try:
            pred = _decode_rle(submission.at[image_id, "rle"])
        except ParticipantVisibleError as e:
            raise ParticipantVisibleError(f"Imagem '{image_id}': {e}")
        counts += _pixel_counts(gt, pred)

    tp, fp, fn, tn = (float(c) for c in counts)
    if tp + fp + fn == 0:
        raise ValueError("IoU indefinido (sem pixels de caminho no GT nem na predição): verifique o solution.csv.")
    iou = tp / (tp + fp + fn)
    dice = 2 * tp / (2 * tp + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    # --- combinação ---------------------------------------------------------
    g = iou
    e = min(1.0, t_limit_ms / latency_ms)
    c = min(1.0, m_limit_mb / model_size_mb)
    final = 100.0 * (g ** EXP_G) * (e ** EXP_E) * (c ** EXP_C)

    return {
        "score": float(final), "G": float(g), "E": e, "C": c,
        "iou": float(iou), "dice": float(dice), "precision": float(precision), "recall": float(recall),
        "latency_ms": latency_ms, "model_size_mb": model_size_mb,
    }


def score(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    row_id_column_name: str,
    t_limit_ms: float = T_LIMIT_MS,
    m_limit_mb: float = M_LIMIT_MB,
) -> float:
    """
    Crop Row Path Segmentation Challenge - Score combinado (quanto maior, melhor; máximo 100).

    Score = 100 * G^0.70 * E^0.20 * C^0.10, com
      G = IoU da classe `path`                  (qualidade da segmentação)
      E = min(1, 100 ms / latência mediana)      (eficiência de inferência em CPU)
      C = min(1, 50 MiB / tamanho do modelo)    (compactação)

    IoU: TP / (TP + FP + FN) sobre todos os pixels do conjunto (não imagem a imagem).

    Submissão: colunas id, rle, latency_ms, model_size_mb (veja a aba Data).

    Exemplos (2 imagens; predição perfeita, 100 ms, 50 MiB => E = C = 1):
    >>> gt = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8); gt[128:] = 1
    >>> sol = pd.DataFrame({"id": ["a", "b"], "rle": [_encode_rle(gt)] * 2,
    ...                     "latency_ms": [0.0, 0.0], "model_size_mb": [0.0, 0.0]})
    >>> sub = pd.DataFrame({"id": ["a", "b"], "rle": [_encode_rle(gt)] * 2,
    ...                     "latency_ms": [100.0, 100.0], "model_size_mb": [50.0, 50.0]})
    >>> round(score(sol, sub, "id"), 4)
    100.0

    Latência mediana de 500 ms (E = 0.2) reduz o score por 0.2 ** 0.2:
    >>> sub["latency_ms"] = 500.0
    >>> round(score(sol, sub, "id"), 2)
    72.48

    Predição que acerta o caminho mas pinta 1/4 extra da imagem (TP = 1/2, FP = 1/4, IoU = 2/3):
    >>> sub["latency_ms"] = 100.0
    >>> pred = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8); pred[64:] = 1
    >>> sub["rle"] = _encode_rle(pred)
    >>> round(compute_metrics(sol, sub, "id")["iou"], 4)
    0.6667
    >>> round(score(sol, sub, "id"), 2)
    75.29
    """
    return float(compute_metrics(solution, submission, row_id_column_name, t_limit_ms, m_limit_mb)["score"])