"""Turma sintética para validar a auditoria: python -m unittest discover tests -v"""
import json, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import metric as M

def cell(kind, src, text=None):
    c = dict(cell_type=kind, metadata={}, source=src.splitlines(True))
    if kind == "code":
        c.update(execution_count=None, outputs=[dict(output_type="stream", name="stdout", text=[text])] if text else [])
    return c

BASE = [
    ("markdown", "| 1 | *(escreva aqui)* | *(escreva aqui)* |\n**Nome da equipe no Kaggle:** *(escreva aqui)*"),
    ("code", "TRAIN = True\nWEIGHTS_PATH = 'x'"),
    ("code", "CFG = dict(\n    n_epochs=15,\n    lr=3e-4,\n    weight_decay=1e-4,\n)\nTHRESHOLD = 0.5"),
    ("code", "def build(model, cfg):\n    # TODO 8\n    loss_fn = ...\n    optimizer = ...\n    return loss_fn, optimizer"),
    ("code", "def aug(img, mask):\n    # TODO 2\n    mask = ...\n    return img, mask"),
    ("code", "print('inferência')"),
    ("markdown", "### Diagnóstico\n> *(escreva aqui)*"),
]
LOSS = "    loss_fn = nn.BCEWithLogitsLoss()\n    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg['lr'], weight_decay=cfg['weight_decay'])\n    return loss_fn, optimizer"
AUG = "    mask = torch.from_numpy(mask).unsqueeze(0).float()\n    return img, mask"
EXT = ("def focal(logits, y, g=2.0):\n    p = torch.sigmoid(logits)\n    pt = p * y + (1 - p) * (1 - y)\n    w = (1 - pt) ** g\n"
       "    return (w * nn.functional.binary_cross_entropy_with_logits(logits, y, reduction='none')).mean()\n"
       "scale_factor = 0.75  # reduz a resolução na inferência para ganhar velocidade\nboost_lr = 1.5e-3\nfoo = [p for p in range(9) if p % 2]\n"
       "def smooth(m):\n    k = np.ones((3, 3)) / 9\n    return m\nclass_weight = torch.tensor([0.3, 0.7])")
EXT_RENAMED = (EXT.replace("focal", "mix_loss").replace("logits", "z").replace("scale_factor", "sf").replace("boost_lr", "lr2")
               .replace("foo", "bar").replace("smooth", "blur").replace("class_weight", "cw").replace(" p ", " q ").replace("pt", "u"))
TEXT_A = "O modelo generaliza bem até a época 9, depois o gap treino-validação sobe para 0.031, sinal de overfitting leve."
TEXT_B = TEXT_A.replace("generaliza bem", "generalizou bem").replace("sobe para", "subiu para")

def make_nb(path, team, who, loss=LOSS, cfg_lr="3e-4", comment="", diag="", ext=None, latency=100.0, size=54.98, dataset="aluno/pesos"):
    cells = [dict(c) for c in [cell(k, s) for k, s in BASE]]
    cells[0] = cell("markdown", f"| 1 | *{who}* | *a@x.br* |\n**Nome da equipe no Kaggle:** *{team}*")
    cells[2] = cell("code", BASE[2][1].replace("3e-4", cfg_lr))
    cells[3] = cell("code", BASE[3][1].split("    loss_fn")[0].replace("loss_fn = ...", "") + comment + "\n" + LOSS)
    cells[4] = cell("code", BASE[4][1].split("    mask = ...")[0] + AUG)
    cells[5] = cell("code", "print('inferência')", f"Pesos: /kaggle/input/datasets/{dataset}/best.pt\n20 imagens | latência mediana no teste: {latency:.1f} ms\nTamanho do modelo: {size:.2f} MiB")
    cells[6] = cell("markdown", "### Diagnóstico\n> *" + diag + "*")
    if ext:
        cells.append(cell("code", ext))
    Path(path).write_text(json.dumps(dict(cells=cells, metadata={}, nbformat=4, nbformat_minor=4)))

def gt_mask(rng):
    m = np.zeros((256, 256), np.uint8); x = rng.integers(60, 140); m[:, x:x + 80] = 1; return m

def noisy(gt, rng, rate):
    flip = rng.random(gt.shape) < rate
    return np.where(flip, 1 - gt, gt).astype(np.uint8)

class AuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp()); t = cls.tmp
        (t / "nbs").mkdir(); (t / "subs").mkdir()
        rng = np.random.default_rng(0)
        gts = [gt_mask(rng) for _ in range(20)]
        ids = [f"i{k}" for k in range(20)]
        pd.DataFrame(dict(id=ids, rle=[M._encode_rle(g) for g in gts], latency_ms=0.0, model_size_mb=0.0, Usage="Private")).to_csv(t / "sol.csv", index=False)
        # t1 e t2: baseline honesto (mesmas máscaras-base com ruído mínimo independente); t3: config diferente, mesmas máscaras
        shared = [noisy(g, rng, 0.03) for g in gts]
        preds = {
            "t1": [noisy(s, rng, 0.001) for s in shared], "t2": [noisy(s, rng, 0.001) for s in shared],
            "t3": [noisy(s, rng, 0.001) for s in shared],
            "t4": [noisy(g, rng, 0.03) for g in gts], "t5": [noisy(g, rng, 0.03) for g in gts],
            "t6": None, "t7": [noisy(g, rng, 0.03) for g in gts], "t8": [noisy(g, rng, 0.03) for g in gts],
        }
        lat = {k: 100 + rng.normal(0, 5, 20) + 10 * i for i, k in enumerate(preds)}
        preds["t6"] = preds["t1"]; lat["t6"] = lat["t1"].copy()                      # CSV copiado do t1
        for k, p in preds.items():
            pd.DataFrame(dict(id=ids, rle=[M._encode_rle(m) for m in p], latency_ms=lat[k], model_size_mb=54.98)).to_csv(t / "subs" / f"{k}.csv", index=False)
        make_nb(t / "nbs/t1.ipynb", "Time 1", "Ana Silva", diag="Meu diagnóstico próprio do time um, curvas ok.", latency=float(np.median(lat["t1"])), dataset="ana/pesos")
        make_nb(t / "nbs/t2.ipynb", "Time 2", "Bia Souza", comment="    # perda e otimizador", diag="Outra análise completamente diferente com números 0.91.", latency=float(np.median(lat["t2"])), dataset="bia/pesos")
        make_nb(t / "nbs/t3.ipynb", "Time 3", "Caio Lima", cfg_lr="1e-3", diag="Aqui o learning rate maior acelerou a convergência, val 0.94.", latency=float(np.median(lat["t3"])), dataset="caio/pesos")
        make_nb(t / "nbs/t4.ipynb", "Time 4", "Dani Reis", diag=TEXT_A, ext=EXT, latency=float(np.median(lat["t4"])), dataset="dani/pesos")
        make_nb(t / "nbs/t5.ipynb", "Time 5", "Edu Cruz", diag=TEXT_B, ext=EXT_RENAMED, latency=float(np.median(lat["t5"])), dataset="edu/pesos")
        make_nb(t / "nbs/t6.ipynb", "Time 6", "Fabi Dias", diag="Texto próprio do time seis sobre o limiar.", latency=88.0, dataset="fabi/pesos")   # imprime latência ≠ CSV
        make_nb(t / "nbs/t7.ipynb", "Time 7", "Gil Nunes", diag="Análise sete, curvas e gap de 0.02 na época 7.", latency=float(np.median(lat["t7"])), dataset="ana/pesos")  # mesmo dataset de pesos do t1
        make_nb(t / "nbs/t8.ipynb", "Time 8", "Helo Prado", diag="Oito: o limiar 0.45 ganhou 0.0003 de IoU.", latency=float(np.median(lat["t8"])), dataset="helo/pesos")
        base = [cell(k, s) for k, s in BASE]
        Path(t / "base.ipynb").write_text(json.dumps(dict(cells=base, metadata={}, nbformat=4, nbformat_minor=4)))
        subprocess.run([sys.executable, str(ROOT / "scripts/audit_plagio.py"), "--base", str(t / "base.ipynb"), "--notebooks", str(t / "nbs"),
                        "--submissions", str(t / "subs"), "--solution", str(t / "sol.csv"), "--out", str(t / "out")], check=True, capture_output=True)
        cls.pairs = pd.read_csv(t / "out/pairs.csv"); cls.nbc = pd.read_csv(t / "out/notebooks.csv")

    def pair(self, a, b):
        r = self.pairs[((self.pairs.a == a) & (self.pairs.b == b)) | ((self.pairs.a == b) & (self.pairs.b == a))]
        return r.iloc[0]

    def test_baseline_twins_are_not_accused(self):
        r = self.pair("t1", "t2")
        self.assertIn(r.severity, ("INFO", "-"), r.reasons)

    def test_similar_masks_with_different_config_is_high(self):
        r = self.pair("t1", "t3")
        self.assertEqual(r.severity, "ALTO"); self.assertIn("diferem no treino", r.reasons)

    def test_copied_csv_latencies(self):
        r = self.pair("t1", "t6")
        self.assertEqual(r.severity, "ALTO"); self.assertIn("latências", r.reasons)

    def test_notebook_csv_mismatch(self):
        r = self.nbc[self.nbc.notebook == "t6.ipynb"].iloc[0]
        self.assertEqual(r.severity, "ALTO"); self.assertIn("≠ CSV", r.notes)

    def test_renamed_copy_and_paraphrased_text(self):
        r = self.pair("t4", "t5")
        self.assertIn(r.severity, ("ALTO", "MÉDIO")); self.assertIn("texto muito parecido", r.reasons)

    def test_shared_weights_dataset(self):
        self.assertIn("mesmo dataset de pesos", self.pair("t1", "t7").reasons)

    def test_independent_pair_is_quiet(self):
        self.assertEqual(self.pair("t7", "t8").severity, "-", self.pair("t7", "t8").reasons)

if __name__ == "__main__":
    unittest.main()
