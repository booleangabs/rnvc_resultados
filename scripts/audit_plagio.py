#!/usr/bin/env python3
"""Auditoria combinada de similaridade: notebooks (.ipynb) + submissões (.csv).

Por que não basta comparar arquivos? O notebook-base é determinístico (seed 42, split fixo,
CFG padrão): dois alunos que só completam os TODOs produzem código, métricas, gráficos e até
máscaras quase idênticos SEM copiar. Por isso o script mede só o que o base não explica:

  1. Código/texto "autoral": só o que difere do base (TODOs preenchidos + células novas).
     Cada linha vale por sua raridade na turma (idf): uma linha que todos escreveram vale 0;
     uma linha idêntica em só 2 notebooks vale muito. Texto livre é comparado por n-gramas.
  2. Evidências de execução: dataset de pesos (owner/nome), hashes dos gráficos, números
     impressos (latência/tamanho do teste).
  3. Notebook x CSV: a latência mediana e o tamanho que o notebook imprimiu têm que bater
     com o CSV entregue (senão o CSV não saiu daquele notebook).
  4. CSV x CSV: latências idênticas (cópia de arquivo), máscaras idênticas e sobreposição de
     ERROS contra o gabarito (modelos independentes erram em lugares diferentes).
  5. Cruzamento: máscaras parecidas só são "explicadas" se os dois notebooks têm a mesma
     configuração e o mesmo código de treino; se as configs diferem, vira alerta.

Uso:
  python scripts/audit_plagio.py --base base.ipynb --notebooks notebooks/ \\
      --submissions data/submissions --solution data/private/solution.csv --out audit/

Mapeamento notebook -> time (nesta ordem): --map map.csv (colunas notebook,team_id);
nome do arquivo igual ao team_id; nome da equipe/integrantes na 1ª célula; números impressos
batendo com um CSV. Saídas: audit/report.md, audit/pairs.csv, audit/notebooks.csv.
"""
import argparse, ast, builtins, difflib, hashlib, itertools, json, keyword, re, sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metric as M

HIGH, MED, INFO = "ALTO", "MÉDIO", "INFO"
SEV = {HIGH: 3, MED: 2, INFO: 1}
ENV_KEYS = {"TRAIN", "PRETRAINED", "WEIGHTS_PATH", "WORK_DIR", "DATA_DIR", "T_LIMIT_MS", "M_LIMIT_MB"}
KEEP = set(dir(builtins)) | {"torch", "nn", "np", "pd", "plt", "optim", "F", "self", "cfg", "CFG", "models",
                              "data", "os", "glob", "Image", "sns", "tqdm", "time", "random"}
# limiares (ajuste aqui)
TXT_NEAR_DUP = 0.60      # Jaccard de 5-gramas de caracteres para considerar parágrafos "o mesmo texto"
LAT_EQUAL_FRAC = 0.02    # fração de imagens com latência idêntica ao float (execuções reais: ~0)
LAT_CORR = 0.90          # correlação de latências por imagem (execuções independentes: ~0)
ERR_Z = 3.5              # z robusto da sobreposição de erros entre CSVs
CODE_MED, CODE_HIGH = 5, 12   # "linhas exclusivas equivalentes" em comum (ver idf_table)
NB_CSV_TOL_MS, NB_CSV_TOL_MIB = 0.15, 0.06


# ----------------------------------------------------------------------------- notebooks
def load_nb(path):
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    cells = [dict(type=c["cell_type"], src="".join(c["source"]), outputs=c.get("outputs", [])) for c in nb["cells"]]
    return cells, nb.get("metadata", {})


def align(base, cells):
    """Para cada célula do aluno: ('same'|'edit', idx_base) ou ('new', None)."""
    bs, ss = [c["src"] for c in base], [c["src"] for c in cells]
    out = [("new", None)] * len(ss)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, bs, ss, autojunk=False).get_opcodes():
        if tag == "equal":
            for k in range(j2 - j1):
                out[j1 + k] = ("same", i1 + k)
        elif tag == "replace":
            used = set()

            def sim(i, j):  # texto parecido OU linhas do base preservadas (resposta longa dilui a razão)
                bl = {l.strip() for l in bs[i].splitlines() if l.strip()}
                sl = {l.strip() for l in ss[j].splitlines()}
                return max(difflib.SequenceMatcher(None, bs[i], ss[j]).ratio(), len(bl & sl) / max(len(bl), 1))
            for j in range(j1, j2):
                best = max(range(i1, i2), key=lambda i: sim(i, j))
                r = sim(best, j)
                if r >= 0.4 and best not in used:
                    used.add(best); out[j] = ("edit", best)
    return out


def split_comment(line):
    q = None
    for i, ch in enumerate(line):
        if q:
            q = None if ch == q else q
        elif ch in "'\"":
            q = ch
        elif ch == "#":
            return line[:i], line[i + 1:]
    return line, ""


def structural(code):
    """Linha com identificadores próprios trocados por N (pega cópia com variáveis renomeadas)."""
    def sub(m):
        w = m.group(0)
        prev = code[:m.start()].rstrip()[-1:]
        return w if (w in KEEP or keyword.iskeyword(w) or prev == ".") else "N"
    return re.sub(r"[A-Za-z_]\w*", sub, re.sub(r"\s+", "", code))


def authored(base, cells, al):
    """Átomos de código (c: literal, m: comentário, s: estrutural) e parágrafos de texto do aluno."""
    atoms, paras = set(), []
    for c, (tag, bi) in zip(cells, al):
        if tag == "same":
            continue
        old = Counter(l.strip() for l in base[bi]["src"].splitlines()) if tag == "edit" else Counter()
        new = [l.strip() for l in c["src"].splitlines() if l.strip()]
        added = []
        for l in new:
            if old[l] > 0:
                old[l] -= 1
            else:
                added.append(l)
        if c["type"] == "markdown":
            if bi == 0:      # tabela de identificação (nomes) não é texto autoral
                continue
            txt = re.sub(r"[>*_#`|]+", " ", " ".join(added))
            paras += [re.sub(r"\s+", " ", p).strip() for p in re.split(r"(?<=[.!?])\s+", txt) if len(p.strip()) >= 30]
            continue
        for l in added:
            code, com = split_comment(l)
            code = re.sub(r"\s+", "", code)
            if len(code) >= 6 and code not in {"...", "pass"}:
                atoms.add("c:" + code); atoms.add("s:" + structural(code))
            if len(com.strip()) >= 12:
                atoms.add("m:" + re.sub(r"\s+", " ", com.strip().lower()))
    return atoms, paras


def parse_cfg(cells):
    out = {}
    for c in cells:
        if c["type"] != "code" or "CFG" not in c["src"]:
            continue
        try:
            tree = ast.parse(c["src"])
        except SyntaxError:
            continue
        for n in tree.body:
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
                name = n.targets[0].id
                if name == "CFG" and isinstance(n.value, ast.Call):
                    for kw in n.value.keywords:
                        out["CFG." + kw.arg] = ast.unparse(kw.value)
                elif name.isupper() and name not in ENV_KEYS:
                    out[name] = ast.unparse(n.value)
    return out


def img_hash(o):
    d = o["data"]["image/png"]
    return hashlib.md5((d if isinstance(d, str) else "".join(d)).encode()).hexdigest()[:10]


def run_evidence(cells, al, meta):
    text = "\n".join("".join(o.get("text", "")) for c in cells for o in c["outputs"] if o["output_type"] == "stream")
    allsrc = text + "\n".join(c["src"] for c in cells)
    f = lambda pat: (float(m.group(1)) if (m := re.search(pat, text)) else None)
    plots = {}
    for c, (_, bi) in zip(cells, al):
        hs = [img_hash(o) for o in c["outputs"] if "data" in o and "image/png" in o["data"]]
        if hs and bi is not None:
            plots[bi] = tuple(hs)
    pm = meta.get("papermill", {})
    return dict(
        test_latency=f(r"lat[êe]ncia mediana no teste:\s*([\d.]+)"), test_n=f(r"(\d+) imagens \|"),
        model_mib=f(r"Tamanho do modelo:\s*([\d.]+)"), val_iou=f(r"limiar atual [\d.]+: IoU = ([\d.]+)"),
        datasets=sorted(set(re.findall(r"/kaggle/input/datasets/([^/\s'\"]+/[^/\s'\"]+)", allsrc))),
        plots=plots, run_stamp=(pm.get("start_time"), pm.get("end_time")) if pm.get("start_time") else None)


def identity(cells):
    head = cells[0]["src"] if cells else ""
    names = re.findall(r"\|\s*\d\s*\|\s*\*?([^|*]+?)\*?\s*\|", head) + re.findall(r"equipe no Kaggle:\*\*\s*\*?([^*\n]+)", head)
    return [n.strip() for n in names if n.strip() and "escreva" not in n]


TRAIN_KEYS = re.compile(r"loss|optim|\blr\b|augment|flip|scheduler|freeze|encoder|dropout|weight_decay|n_epochs|"
                        r"resize|rotate|jitter|blur|crop|class\s+\w+\(nn\.Module\)|lr_scheduler|clip_grad|amp|autocast", re.I)


def is_todo(src):
    return bool(re.search(r"TODO|=\s*\.\.\.|return \.\.\.|^\s*\.\.\.\s*$", src, re.M))


def sig(src):
    try:
        return ast.dump(ast.parse(src))
    except SyntaxError:
        return re.sub(r"\s+", "", src)


def pipeline_info(base, cells, al):
    """Assinatura do que afeta o treino: respostas dos TODOs (AST, ignora comentários/formatação)
    e linhas de treino fora dos TODOs (células novas ou edições)."""
    sem, ext = {}, set()
    for c, (tag, bi) in zip(cells, al):
        if c["type"] != "code" or tag == "same":
            continue
        if tag == "edit" and is_todo(base[bi]["src"]):
            sem[bi] = sig(c["src"])
        else:
            old = {l.strip() for l in base[bi]["src"].splitlines()} if tag == "edit" else set()
            for l in c["src"].splitlines():
                code = split_comment(l)[0].strip()
                if code and l.strip() not in old and TRAIN_KEYS.search(code) and "CFG" not in code and "T_LIMIT" not in code:
                    ext.add(re.sub(r"\s+", "", code))
    return sem, ext


def read_notebooks(base_path, nb_dir):
    base, _ = load_nb(base_path)
    nbs = {}
    for p in sorted(Path(nb_dir).glob("*.ipynb")):
        cells, meta = load_nb(p)
        al = align(base, cells)
        atoms, paras = authored(base, cells, al)
        sem, ext = pipeline_info(base, cells, al)
        nbs[p.name] = dict(name=p.name, cfg=parse_cfg(cells), atoms=atoms, paras=paras, sem=sem, ext=ext,
                           ev=run_evidence(cells, al, meta), who=identity(cells))
    return nbs


def idf_table(nbs):
    """Peso de cada átomo = raridade na turma, normalizada: 1 = linha que só o par possui,
    0 = linha que todos têm. Assim 'linhas exclusivas equivalentes' é comparável entre turmas."""
    n = len(nbs)
    df = Counter(a for v in nbs.values() for a in v["atoms"])
    den = np.log2(n / 2) if n > 2 else 1.0
    return {a: min(1.0, np.log2(n / k) / den) for a, k in df.items()}, df


def wset(atoms, idf, kinds):
    return {a: idf[a] for a in atoms if a[0] in kinds}


def evidence(a, b, idf, kinds):
    """Soma dos pesos dos átomos que os dois notebooks compartilham (≈ nº de linhas exclusivas do par)."""
    wa, wb = wset(a, idf, kinds), wset(b, idf, kinds)
    shared = {x: wa[x] for x in wa.keys() & wb.keys() if wa[x] > 0}
    return sum(shared.values()), shared


def shingles(t):
    t = re.sub(r"\W+", " ", t.lower()).strip()
    return {t[i:i + 5] for i in range(max(1, len(t) - 4))}


def text_matches(pa, pb):
    sb = [(p, shingles(p)) for p in pb]
    out = []
    for p in pa:
        s = shingles(p)
        best = max(((len(s & s2) / len(s | s2), q) for q, s2 in sb), default=(0, ""))
        if best[0] >= TXT_NEAR_DUP:
            out.append((best[0], p, best[1]))
    return sorted(out, reverse=True)


def compare_nbs(a, b, idf):
    raw, sh_raw = evidence(a["atoms"], b["atoms"], idf, "cm")
    st, sh_st = evidence(a["atoms"], b["atoms"], idf, "s")
    tm = text_matches(a["paras"], b["paras"])
    ea, eb = a["ev"], b["ev"]
    same_plots = sum(1 for k in ea["plots"].keys() & eb["plots"].keys() if ea["plots"][k] == eb["plots"][k])
    cfg_diff = sorted(k for k in set(a["cfg"]) | set(b["cfg"]) if a["cfg"].get(k) != b["cfg"].get(k))
    if cfg_diff or a["ext"] != b["ext"]:
        pipeline = "diferente"
    else:
        pipeline = "igual" if a["sem"] == b["sem"] else "variante"
    detail = cfg_diff + sorted(a["ext"] ^ b["ext"])[:3]
    return dict(pipeline=pipeline, pipeline_detail=detail, code_ev=raw, struct_ev=st, shared_atoms=sorted(sh_raw, key=sh_raw.get, reverse=True)[:6],
                text_matches=tm, same_plots=same_plots, n_plots=len(ea["plots"].keys() & eb["plots"].keys()),
                cfg_diff=cfg_diff, shared_datasets=sorted(set(ea["datasets"]) & set(eb["datasets"])),
                same_stamp=bool(ea["run_stamp"] and ea["run_stamp"] == eb["run_stamp"]),
                same_val_iou=ea["val_iou"] is not None and ea["val_iou"] == eb["val_iou"])


# ----------------------------------------------------------------------------- CSVs
def csv_pairs(sol, subs):
    ids = list(subs)
    n = len(ids)
    inter, uni, pint, puni, ident = (np.zeros((n, n)) for _ in range(5))
    for iid in sol.index:
        g = M._decode_rle(sol.at[iid, "rle"]).ravel().astype(bool)
        raw = [subs[t].at[iid, "rle"] for t in ids]
        P = np.stack([M._decode_rle(r).ravel().astype(bool) for r in raw])
        E = (P ^ g).astype(np.float32); Pf = P.astype(np.float32)
        s = E.sum(1); x = E @ E.T; inter += x; uni += s[:, None] + s[None] - x
        q = Pf.sum(1); y = Pf @ Pf.T; pint += y; puni += q[:, None] + q[None] - y
        ident += np.array([[a == b for b in raw] for a in raw])
    lat = np.stack([subs[t].loc[sol.index, "latency_ms"].to_numpy(float) for t in ids])
    rows = []
    for i, j in itertools.combinations(range(n), 2):
        la, lb = lat[i], lat[j]
        rows.append(dict(a=ids[i], b=ids[j], err_jacc=inter[i, j] / max(uni[i, j], 1), pred_iou=pint[i, j] / max(puni[i, j], 1),
                         ident_frac=ident[i, j] / len(sol), lat_equal=float(np.mean(la == lb)),
                         lat_corr=float(np.corrcoef(la[5:], lb[5:])[0, 1]),
                         size_equal=bool(subs[ids[i]]["model_size_mb"].iloc[0] == subs[ids[j]]["model_size_mb"].iloc[0])))
    df = pd.DataFrame(rows)
    if len(df) >= 6:
        med = df.err_jacc.median(); mad = max(1.4826 * (df.err_jacc - med).abs().median(), 0.01)
        df["err_z"] = (df.err_jacc - med) / mad
    else:
        df["err_z"] = np.nan
    return df


# ----------------------------------------------------------------------------- mapeamento
def slug(t):
    return re.sub(r"^\d+[_-]", "", t).lower()


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def map_notebooks(nbs, team_ids, csv_stats, map_csv=None):
    explicit = dict(pd.read_csv(map_csv)[["notebook", "team_id"]].values) if map_csv else {}
    mapping = {}
    for name, nb in nbs.items():
        stem = re.sub(r"\.ipynb$", "", name)
        by_out = [t for t, s in csv_stats.items() if nb["ev"]["test_latency"] is not None
                  and abs(s["lat"] - nb["ev"]["test_latency"]) <= NB_CSV_TOL_MS]
        how = None
        if name in explicit: team, how = explicit[name], "mapa"
        elif stem.lower() in {t.lower() for t in team_ids}:
            team, how = next(t for t in team_ids if t.lower() == stem.lower()), "nome do arquivo"
        else:
            sc = {t: max([difflib.SequenceMatcher(None, norm(slug(t).replace("_", " ")), norm(w)).ratio() for w in nb["who"]] or [0])
                  for t in team_ids}
            team = max(sc, key=sc.get) if sc and max(sc.values()) >= 0.75 else None
            how = "nome na 1ª célula" if team else None
        mapping[name] = dict(team=team, how=how, by_output=by_out)
    return mapping


# ----------------------------------------------------------------------------- veredito
def judge_pair(row, nbc):
    """Lista de (severidade, motivo) para um par de times/notebooks."""
    r = []
    if row["lat_equal"] >= LAT_EQUAL_FRAC:
        r.append((HIGH, f"{row['lat_equal']:.0%} das latências por imagem idênticas ao float: CSV copiado/editado"))
    if row["lat_corr"] >= LAT_CORR:
        r.append((HIGH, f"latências por imagem correlacionadas (r={row['lat_corr']:.2f}); execuções independentes dão r≈0"))
    if row["ident_frac"] >= 0.5:
        r.append((HIGH, f"{row['ident_frac']:.0%} das máscaras são byte a byte idênticas"))
    elif row["ident_frac"] > 0.05:
        r.append((MED, f"{row['ident_frac']:.0%} das máscaras idênticas"))
    mask_similar = (not np.isnan(row["err_z"]) and row["err_z"] >= ERR_Z) or row["ident_frac"] > 0.05
    if mask_similar:
        msg = f"máscaras muito parecidas (erros sobrepostos {row['err_jacc']:.0%}, IoU entre predições {row['pred_iou']:.3f})"
        if nbc is None:
            r.append((MED, msg + "; sem notebook para um dos times, não dá para explicar"))
        elif nbc["pipeline"] == "igual":
            r.append((INFO, msg + "; mesma config e mesmo código de treino: esperado do baseline determinístico"))
        elif nbc["pipeline"] == "variante":
            r.append((MED, msg + "; config igual, mas respostas dos TODOs diferem na implementação: confira se mudam o resultado"))
        else:
            r.append((HIGH, msg + f"; MAS os notebooks diferem no treino ({', '.join(nbc['pipeline_detail'])[:120]}): isso não explica"))
    if nbc:
        if nbc["same_stamp"]:
            r.append((HIGH, "mesmo carimbo de execução (papermill start/end)"))
        if nbc["shared_datasets"]:
            r.append((MED, "usam o mesmo dataset de pesos: " + ", ".join(nbc["shared_datasets"])))
        for sc, pa, pb in nbc["text_matches"][:3]:
            r.append((HIGH if sc >= 0.8 else MED, f"texto muito parecido ({sc:.0%}): “{pa[:90]}” ≈ “{pb[:90]}”"))
        if nbc["code_ev"] >= CODE_MED and nbc["shared_atoms"]:
            r.append((HIGH if nbc["code_ev"] >= CODE_HIGH else MED,
                      f"≈{nbc['code_ev']:.0f} linhas/comentários autorais raros na turma em comum, ex.: {nbc['shared_atoms'][0][2:70]}"))
        elif nbc["struct_ev"] >= CODE_MED and nbc["code_ev"] <= 0.5 * nbc["struct_ev"]:
            r.append((MED, f"mesma estrutura de código com identificadores diferentes (≈{nbc['struct_ev']:.0f} linhas estruturais raras em comum, só ≈{nbc['code_ev']:.0f} literais): possível renomeação"))
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True); ap.add_argument("--notebooks", required=True)
    ap.add_argument("--submissions", required=True); ap.add_argument("--solution", required=True)
    ap.add_argument("--map"); ap.add_argument("--out", default="audit")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    sol = pd.read_csv(a.solution).set_index("id")
    subs = {p.stem: pd.read_csv(p).set_index("id") for p in sorted(Path(a.submissions).glob("*.csv"))}
    stats = {t: dict(lat=float(s.latency_ms.median()), mib=float(s.model_size_mb.iloc[0]), n=len(s)) for t, s in subs.items()}
    nbs = read_notebooks(a.base, a.notebooks)
    idf, _ = idf_table(nbs) if nbs else ({}, None)
    mp = map_notebooks(nbs, list(subs), stats, a.map)
    team_nb = {m["team"]: n for n, m in mp.items() if m["team"]}

    # --- notebook x CSV
    chk = []
    for name, nb in nbs.items():
        m, ev = mp[name], nb["ev"]; sev, why = INFO, []
        t = m["team"]
        if t is None:
            sev, why = MED, ["não consegui ligar o notebook a um time; use --map"]
            if m["by_output"]:
                why.append("os números impressos batem com o CSV de: " + ", ".join(m["by_output"]))
        else:
            s = stats[t]
            if ev["test_latency"] is None:
                sev, why = MED, ["notebook sem output de latência no teste (não foi executado ou foi limpo)"]
            else:
                if abs(ev["test_latency"] - s["lat"]) > NB_CSV_TOL_MS:
                    sev = HIGH; why.append(f"latência mediana do notebook ({ev['test_latency']:.1f} ms) ≠ CSV ({s['lat']:.1f} ms)")
                    if m["by_output"]:
                        why.append("o notebook bate com o CSV de: " + ", ".join(m["by_output"]))
                if ev["model_mib"] is not None and abs(ev["model_mib"] - s["mib"]) > NB_CSV_TOL_MIB:
                    sev = HIGH; why.append(f"tamanho do notebook ({ev['model_mib']:.2f} MiB) ≠ CSV ({s['mib']:.2f} MiB)")
                if ev["test_n"] and int(ev["test_n"]) != s["n"]:
                    sev = HIGH; why.append(f"{int(ev['test_n'])} imagens no notebook vs {s['n']} no CSV")
                if not why:
                    why = ["números do notebook batem com o CSV"]
        chk.append(dict(notebook=name, team=t, mapped_by=m["how"], severity=sev, notes="; ".join(why), identity="; ".join(nb["who"][:3])))
    pd.DataFrame(chk).to_csv(out / "notebooks.csv", index=False)

    # --- pares
    pairs = csv_pairs(sol, subs)
    res = []
    for _, row in pairs.iterrows():
        na, nb_ = team_nb.get(row.a), team_nb.get(row.b)
        nbc = compare_nbs(nbs[na], nbs[nb_], idf) if na and nb_ else None
        reasons = judge_pair(row, nbc)
        res.append(dict(row, notebook_a=na, notebook_b=nb_, code_ev=nbc and nbc["code_ev"], struct_ev=nbc and nbc["struct_ev"], pipeline=nbc and nbc["pipeline"],
                        text_dups=nbc and len(nbc["text_matches"]), same_plots=nbc and f"{nbc['same_plots']}/{nbc['n_plots']}",
                        severity=max((s for s, _ in reasons), key=SEV.get, default="-"),
                        reasons=" | ".join(f"[{s}] {m}" for s, m in sorted(reasons, key=lambda x: -SEV[x[0]]))))
    # pares só de notebooks (times sem CSV mapeado)
    seen = {(r["notebook_a"], r["notebook_b"]) for r in res}
    for (na, A), (nb_, B) in itertools.combinations(nbs.items(), 2):
        if (na, nb_) in seen or (nb_, na) in seen:
            continue
        nbc = compare_nbs(A, B, idf)
        dummy = dict(lat_equal=0, lat_corr=0, ident_frac=0, err_z=np.nan, err_jacc=np.nan, pred_iou=np.nan)
        reasons = judge_pair(dummy, nbc)
        res.append(dict(a=na, b=nb_, notebook_a=na, notebook_b=nb_, code_ev=nbc["code_ev"], struct_ev=nbc["struct_ev"], pipeline=nbc["pipeline"],
                        text_dups=len(nbc["text_matches"]), same_plots=f"{nbc['same_plots']}/{nbc['n_plots']}",
                        severity=max((s for s, _ in reasons), key=SEV.get, default="-"),
                        reasons=" | ".join(f"[{s}] {m}" for s, m in sorted(reasons, key=lambda x: -SEV[x[0]]))))
    df = pd.DataFrame(res)
    if not df.empty:
        df = df.assign(_s=df.severity.map(SEV).fillna(0)).sort_values(["_s", "err_jacc"], ascending=False).drop(columns="_s")
    df.to_csv(out / "pairs.csv", index=False)

    # --- relatório
    L = ["# Auditoria de similaridade\n", f"{len(nbs)} notebooks, {len(subs)} CSVs, {len(sol)} imagens.\n",
         *(["> Atenção: com menos de 6 notebooks a raridade das linhas (idf) é pouco informativa; o código só conta com a turma inteira.\n"] if len(nbs) < 6 else []),
         "Severidade: **ALTO** = evidência difícil de explicar sem cópia; **MÉDIO** = revisar; **INFO** = esperado do baseline.\n",
         "## Notebook x CSV\n", "| notebook | time | ligado por | severidade | notas |", "|---|---|---|---|---|"]
    L += [f"| {c['notebook']} | {c['team'] or '?'} | {c['mapped_by'] or '-'} | {c['severity']} | {c['notes']} |" for c in chk]
    L += ["\n## Pares (do mais ao menos suspeito)\n"]
    for _, r in df.iterrows():
        if r.severity == "-":
            continue
        L.append(f"### {r.severity} · {r.a} × {r.b}")
        L += [f"- {x}" for x in r.reasons.split(" | ")]
    quiet = int((df.severity == "-").sum()) if not df.empty else 0
    L.append(f"\n{quiet} pares sem nenhuma evidência.")
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
