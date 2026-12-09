#!/usr/bin/env python3
"""Gera data/results.json (premiados, menções e ranking) para o site.

Uso:
  python scripts/build_results.py                      # padrões abaixo
  python scripts/build_results.py --split Public       # Private (padrão), Public ou All

Cada CSV em data/submissions/ é um time; o nome do arquivo (sem .csv) é o team_id e
aponta para assets/solution_mds/<team_id>.md. A pontuação usa scripts/metric.py (oficial).
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import metric as M

def display_name(team_id):
    words = re.sub(r"^\d+[_-]", "", team_id).replace("_", " ").title().split()
    return " ".join(w.lower() if w in {"De", "Da", "Do", "Dos", "Das", "E"} and i else w for i, w in enumerate(words))

def per_image_counts(sol, sub):
    out = np.zeros((len(sol), 3))
    for i, (_, r) in enumerate(sol.iterrows()):
        gt, pr = M._decode_rle(r.rle), M._decode_rle(sub.at[r.name, "rle"])
        tp, fp, fn, _ = M._pixel_counts(gt, pr)
        out[i] = tp, fp, fn
    return out

def iou(c):  # c: (n,3) -> IoU acumulado
    tp, fp, fn = c.sum(0); return tp / (tp + fp + fn)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solution", default=ROOT / "data/private/solution.csv")
    ap.add_argument("--submissions", default=ROOT / "data/submissions")
    ap.add_argument("--out", default=ROOT / "data/results.json")
    ap.add_argument("--split", default="Private", choices=["Private", "Public", "All"])
    a = ap.parse_args()

    full = pd.read_csv(a.solution).set_index("id")
    sol = full if a.split == "All" else full[full.Usage == a.split]
    teams = {}
    for f in sorted(Path(a.submissions).glob("*.csv")):
        sub = pd.read_csv(f).set_index("id")
        tid = f.stem
        res = M.compute_metrics(sol.reset_index(), sub.reset_index(), "id")
        lat = sub.loc[sol.index, "latency_ms"].to_numpy(float)
        cnt = per_image_counts(sol, sub)
        pub = full[full.Usage == "Public"]; prv = full[full.Usage == "Private"]
        teams[tid] = dict(
            team_id=tid, name=display_name(tid), has_md=(ROOT / f"assets/solution_mds/{tid}.md").exists(),
            score=res["score"], iou=res["iou"], G=res["G"], E=res["E"], C=res["C"],
            precision=res["precision"], recall=res["recall"],
            latency_ms=res["latency_ms"], model_size_mb=res["model_size_mb"],
            latency_cv=float(lat.std() / lat.mean()),
            iou_public=iou(cnt[(sol.Usage == "Public").to_numpy()]) if a.split == "All" else None,
            _cnt=cnt, _img_iou=np.where(cnt.sum(1) == 0, 1.0, cnt[:, 0] / cnt.sum(1).clip(1)),
        )
    ids = list(teams)
    img = np.stack([teams[t]["_img_iou"] for t in ids])           # (times, imagens)
    hard = img.mean(0) <= np.quantile(img.mean(0), 0.25)           # 25% mais difíceis
    wins = np.bincount(img.argmax(0), minlength=len(ids))
    for k, t in enumerate(ids):
        d = teams[t]; d["hard_iou"] = iou(d["_cnt"][hard]); d["image_wins"] = int(wins[k]); d["iou_var"] = float(img[k].var())

    def award(key, title, emoji, desc, field, fmt, reverse=True):
        rank = sorted(ids, key=lambda t: teams[t][field], reverse=reverse)
        return dict(key=key, title=title, emoji=emoji, desc=desc, fmt=fmt,
                    ranking=[dict(team_id=t, value=teams[t][field]) for t in rank[:3]])

    prizes = [
        award("campeao", "Caixa de chocolate", "box", "Melhor score combinado: 100 · G^0,7 · E^0,2 · C^0,1.", "score", "{:.2f} pts"),
        award("kitkat", "Kit Kat", "kitkat", "Menor modelo: o arquivo de pesos mais leve (MiB).", "model_size_mb", "{:.1f} MiB", False),
        award("barra", "Barra de chocolate", "bar", "Maior precisão: o que o time marca como caminho é caminho de fato. Na navegação, pintar fora da trilha leva o robô para dentro da lavoura.", "precision", "{:.2%}"),
    ]
    mentions = [
        award("relampago", "Relâmpago", "bolt", "Menor latência mediana em CPU.", "latency_ms", "{:.0f} ms", False),
        award("metronomo", "Metrônomo", "metronome", "Latência mais regular entre imagens (menor variação).", "latency_cv", "{:.1%} de variação", False),
        award("recall", "Não deixa passar", "net", "Maior recall: encontrou a maior parte do caminho real.", "recall", "{:.2%}"),
        award("dificeis", "Faro para o difícil", "mountain", "Melhor IoU no quarto de imagens em que todos mais erraram.", "hard_iou", "{:.2%}"),
        award("constancia", "Mão firme", "ruler", "Menor variância do IoU entre as imagens: desempenho parecido em qualquer cenário.", "iou_var", "variância {:.4f}", False),
        award("imagens", "Rei das imagens", "crown", "Mais imagens com o maior IoU individual.", "image_wins", "{:d} imagens"),
    ]
    # explorador de máscaras: melhor, mediana e pior imagem (IoU por imagem) de cada time
    gt_rle = {}
    for k, t in enumerate(ids):
        order = np.argsort(img[k], kind="stable")
        picks = dict(pior=order[0], mediana=order[len(order) // 2], melhor=order[-1])
        sub = pd.read_csv(Path(a.submissions) / f"{t}.csv").set_index("id")
        teams[t]["masks"] = []
        for kind, j in picks.items():
            iid = sol.index[j]; gt_rle[iid] = sol.at[iid, "rle"]
            teams[t]["masks"].append(dict(kind=kind, id=iid, iou=float(img[k][j]), rle=sub.at[iid, "rle"]))
    clean = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}
    board = sorted(teams.values(), key=lambda d: -d["score"])
    out = dict(split=a.split, n_images=len(sol), t_limit_ms=M.T_LIMIT_MS, m_limit_mb=M.M_LIMIT_MB,
               gt=gt_rle, prizes=prizes, mentions=mentions, teams=[clean(d) for d in board])
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(f"{a.out}: {len(board)} times, {len(sol)} imagens ({a.split})")
    for p in prizes + mentions:
        w = p["ranking"][0]; print(f"  {p['title']:<22} {teams[w['team_id']]['name']:<28} {p['fmt'].format(w['value'])}")
    miss = [t for t in ids if not teams[t]["has_md"]]
    if miss: print("sem .md:", ", ".join(miss))

if __name__ == "__main__":
    main()
