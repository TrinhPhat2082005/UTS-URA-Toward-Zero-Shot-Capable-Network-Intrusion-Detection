"""Sinh LAYER2/vlm_run_wf.ipynb: lan chay VLM cua RQ3 tren Layer 1 walk-forward (70 alert, mot bo: B1, seed 0,
fold P1_http_flood).
Cung khuon voi make_vlm_notebook.py (pipeline.run_sample cho tung dong, ghi evidence / text / output tung sample);
khac: ma + checkpoint + pool + KB lay tu Kaggle dataset (wf_kaggle_dataset.py), moi fold mot EvidenceBuilder.

    python LAYER2/experiments/rq4_vlm/make_wf_notebook.py
"""
import json
import os

C = []


def _lines(s):
    lines = s.strip("\n").split("\n")
    return [ln + "\n" for ln in lines[:-1]] + lines[-1:]


def md(s):
    C.append({"cell_type": "markdown", "id": f"cell-{len(C):02d}", "metadata": {}, "source": _lines(s)})


def code(s):
    C.append({"cell_type": "code", "id": f"cell-{len(C):02d}", "execution_count": None, "metadata": {},
              "outputs": [], "source": _lines(s)})


md("""# RQ3 — pipeline day du tren Layer 1 walk-forward (70 alert, B1 · seed 0 · fold P1_http_flood) → bao cao VLM

Moi sample la mot dong flow **tho** (samples.parquet: 35 zero-shot + 35 da biet). Notebook chay lai Layer 1 cua fold
(scaler + AE + XGBoost), TreeSHAP, tra tap R, chon doan KB, ve 5 anh, dung prompt va goi Qwen2.5-VL, bang
`pipeline.run_sample` (giong vlm_run.ipynb). Ket qua (output va context) cua moi sample:

```
<RUN_DIR>/<sample_id>/evidence/   5 anh + top5.json + evidence.json (tra cuu, bang C, doan KB, [A#])
<RUN_DIR>/<sample_id>/text/       system_prompt.txt, user_prompt.txt (prompt day du gui VLM), contexts.json
<RUN_DIR>/<sample_id>/output/     report.md (nguyen van VLM), report.json (parse + trich dan + cham)
<RUN_DIR>/<sample_id>/record.json latency tung chang
<RUN_DIR>/results.jsonl · ragas.jsonl · latency.csv · run_meta.json · MANIFEST.json · samples.parquet
```

Mat ket noi giua chung: chay lai cell **Chay ca lo**, sample da xong duoc bo qua.""")

md("""## 0. Setup Kaggle

1. Add Input: dataset dung tu `kaggle_upload/rq3-vlm-wf` (wf_kaggle_dataset.py): samples, checkpoint walk-forward,
   pool R, KB store va ban chup ma. Khong can GitHub token.
2. Accelerator: GPU T4 x2 (hoac P100). Chay cell cai thu vien, **restart kernel**, roi chay tu cell 1.""")

code('''# Chi chay MOT lan tren Kaggle, xong thi Restart kernel.
# Cung phien ban voi luc train / build pool de nap duoc checkpoint (scaler.pkl la sklearn 1.8) va SHAP trung khop.
!pip install -q -U "bitsandbytes>=0.46.1" qwen-vl-utils "xgboost==3.2.0" "shap==0.51.0" "scikit-learn==1.8.0"''')

md("## 1. Du lieu + ma (tu dataset)")
code('''import os, sys, glob, json, hashlib
sys.dont_write_bytecode = True                     # dataset read-only

ON_KAGGLE = os.path.isdir("/kaggle/working")
if ON_KAGGLE:
    hits = [p for p in glob.glob("/kaggle/input/**/MANIFEST.json", recursive=True)
            if os.path.exists(os.path.join(os.path.dirname(p), "samples.parquet"))]
    assert hits, "Khong thay MANIFEST.json + samples.parquet trong /kaggle/input: da Add Input dataset chua?"
    DS = os.path.dirname(hits[0])
    WORK = "/kaggle/working"
else:                                              # local: mo notebook tu LAYER2/
    DS = os.path.abspath(os.path.join("..", "..", "LAYER2", "kaggle_upload", "rq3-vlm-wf"))
    WORK = os.path.abspath(os.path.join("output", "rq4_vlm_wf"))

CODE = os.path.join(DS, "code", "UTS_URA")
LAYER2 = os.path.join(CODE, "LAYER2")
os.environ["UTS_WF_ROOT"] = os.path.join(DS, "wf")
os.environ["UTS_WF_POOLS"] = os.path.join(DS, "pools")
os.environ["UTS_LAYER1_CODE"] = os.path.join(CODE, "LAYER1", "03_training")
os.environ["UTS_DATA"] = DS
os.environ["UTS_OUT"] = WORK
os.environ["UTS_RESULTS"] = WORK
for p in (LAYER2, os.path.join(LAYER2, "experiments", "rq4_vlm")):
    if p not in sys.path:
        sys.path.insert(0, p)

# kiem ban chup ma va du lieu dung nhu luc dung dataset (sha256 trong MANIFEST)
MANIFEST = json.load(open(os.path.join(DS, "MANIFEST.json"), encoding="utf-8"))
def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
bad = [r for r, s in MANIFEST["files"].items() if _sha(os.path.join(DS, r)) != s]
assert not bad, f"file khac MANIFEST: {bad[:5]}"
print(f"dataset {DS}: {len(MANIFEST['files'])} file khop sha256 | git {MANIFEST['git_head'][:10]} "
      f"({len(MANIFEST['code_uncommitted'])} file chua commit) | KB {MANIFEST['kb_sha256'][:12]}")''')

code('''import shutil, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
assert int(np.__version__.split(".")[0]) >= 2, "scaler.pkl duoc luu voi numpy 2.x: can numpy >= 2"

import config, pipeline, prompts, metrics
import wf_setup as W
from evidence.build import ANOM_Q, EvidenceBuilder
from knowledge_base.retrieve import KnowledgeBase''')

md("""## 2. Tham so lan chay""")
code('''KB_MODE = config.KB_MODE             # "on" | "off"
KB_PARTS = config.KB_PARTS           # profile cicids2018_corrected khong co doan H3
RUN_DIR = os.path.join(WORK, "rq3_vlm_wf")
N_WARMUP = 3                         # sample chay truoc (khong ghi) de nap cache truoc khi do latency
os.makedirs(RUN_DIR, exist_ok=True)
for n in ("MANIFEST.json", "samples.parquet", "sample_plan.json"):
    shutil.copy2(os.path.join(DS, n), os.path.join(RUN_DIR, n))
print(RUN_DIR)''')

md("## 3. Nap KB, benign bounds (CPU) va VLM (GPU); Layer 1 + tap R nap theo fold")
code('''t0 = time.perf_counter()
KB = KnowledgeBase(strict=True, profile=W.PROFILE)
BOUNDS, q = W.benign_bounds()
assert tuple(q) == tuple(ANOM_Q), (q, ANOM_Q)
assert KB.index["kb_sha256"] == MANIFEST["kb_sha256"]
LOAD = {"kb_bounds_s": time.perf_counter() - t0, "fold_s": {}}

def make_eb(fold):
    """EvidenceBuilder cua mot fold: Layer 1 walk-forward (kiem sha256 model) + tap R cua fold."""
    t0 = time.perf_counter()
    eng = W.WFEngine(fold)
    store = W.load_store(fold, feature_names=eng.feature_names)
    eb = EvidenceBuilder(l1=eng, store=store, kb=KB, exclude_labels=[], anomaly_bounds=BOUNDS)
    LOAD["fold_s"][fold] = time.perf_counter() - t0
    print(f"{fold}: tau {eng.threshold:.4f}, tau_zd {store.tau_zd:.4f}, |R| {len(store):,} ({LOAD['fold_s'][fold]:.1f} s)")
    return eb''')
code('''from vlm.runner import VLMRunner
t0 = time.perf_counter()
vlm = VLMRunner()
LOAD["vlm_s"] = time.perf_counter() - t0
print(f"VLM: {LOAD['vlm_s']:.1f} s")''')

md("## 4. Sample")
code('''samples = pd.read_parquet(os.path.join(DS, "samples.parquet"))
print(len(samples), "sample")
samples.groupby(["fold", "kind"]).size().unstack(fill_value=0)''')

md("## 5. Warm-up (khong ghi ket qua) + run_meta")
code('''import torch, xgboost, sklearn, shap, transformers
f0 = W.RUN_FOLDS[0]
eb = make_eb(f0)
pipeline.warmup(eb, samples[samples.fold == f0], N_WARMUP)
tmp = os.path.join(WORK, "_warmup")
pipeline.run_sample(samples[samples.fold == f0].iloc[0], eb, vlm, tmp, KB_MODE, KB_PARTS)   # nap kernel CUDA
shutil.rmtree(tmp, ignore_errors=True)

def write_meta(run_dir, extra=None):
    meta = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "set": W.SET, "seed": W.SEED, "feature_set": W.FS,
            "model": W.MODEL, "kb_profile": W.PROFILE, "kb_sha256": KB.index["kb_sha256"], "kb_mode": KB_MODE,
            "kb_parts": list(KB_PARTS), "anomaly_q": list(ANOM_Q), "folds": MANIFEST["folds"],
            "git_head": MANIFEST["git_head"], "code_uncommitted": MANIFEST["code_uncommitted"],
            "vlm_model": config.VLM_MODEL_ID, "vlm_4bit": config.VLM_LOAD_4BIT,
            "vlm_max_new_tokens": config.VLM_MAX_NEW_TOKENS, "vlm_min_pixels": config.VLM_MIN_PIXELS,
            "vlm_max_pixels": config.VLM_MAX_PIXELS, "vlm_greedy": True,
            "libraries": {m.__name__: m.__version__ for m in (torch, xgboost, sklearn, shap, transformers, np, pd)},
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "load": LOAD, "n_samples": len(samples), "system_prompt": prompts.SYSTEM_PROMPT, **(extra or {})}
    with open(os.path.join(run_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1, default=str)
    return meta

write_meta(RUN_DIR)
print("warm-up xong")''')

md("""## 6. Chay thu 5 sample → `test_5_sample` (**comment ca cell nay khi chay that**)

2 chua biet + 3 da biet, moi mau mot nhan khac nhau, chay toan bo pipeline, roi kiem: du 4 muc, VLM trich dan dung cach
khong, bao cao co bi cat (cham gioi han token) khong, bo nho GPU dinh.""")
code('''# ===== CHAY THU 5 SAMPLE — comment ca cell nay khi chay that =====
TEST_DIR = os.path.join(WORK, "test_5_sample")
os.makedirs(TEST_DIR, exist_ok=True)
pick, used = [], set()
for kind, n in (("zeroshot", 2), ("known", 3)):
    for _, r in samples[samples.kind == kind].iterrows():
        if n and r.Label_Text not in used:
            pick.append(r); used.add(r.Label_Text); n -= 1
EB = {}
write_meta(TEST_DIR, {"test": True})
if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
tok = vlm.processor.tokenizer
for r in pick:
    EB[r.fold] = EB.get(r.fold) or make_eb(r.fold)
    rec = pipeline.run_sample(r, EB[r.fold], vlm, TEST_DIR, KB_MODE, KB_PARTS)
    p = os.path.join(TEST_DIR, r.sample_id, "output", "report.md")
    n_out = len(tok(open(p, encoding="utf-8").read()).input_ids) if os.path.exists(p) else 0
    print(f"\\n{r.sample_id} {r.kind} {r.Label_Text}: alert={rec.get('alert')} flag={rec.get('flagged')} "
          f"lookup={rec.get('pred_label')} sections={rec.get('n_sections')} tech={rec.get('technique_ids')} "
          f"cites={rec.get('n_citations')} unknown={rec.get('n_unknown_citations')} "
          f"mitig={rec.get('n_mitigations')} mitig_ok={rec.get('mitigations_valid')} out_tokens={n_out}/{config.VLM_MAX_NEW_TOKENS}"
          + ("  <-- CO THE BI CAT" if n_out >= config.VLM_MAX_NEW_TOKENS - 10 else "")
          + f" err={rec['run_error']} total={rec['latency_total']:.1f}s")
peak = f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB" if torch.cuda.is_available() else "khong co GPU"
print("\\nGPU peak:", peak)
res_t, lat_t = metrics.load_run(TEST_DIR)
display(metrics.summary(res_t)); display(metrics.latency_table(lat_t))
print(open(os.path.join(TEST_DIR, pick[0].sample_id, "output", "report.md"), encoding="utf-8").read())''')

md("## 7. Chay ca lo (theo fold)")
code('''done = pipeline.done_ids(RUN_DIR)
todo = samples[~samples["sample_id"].isin(done)]
print(f"{len(done)} da xong, con {len(todo)}")
i = 0
for fold in W.RUN_FOLDS:
    rows = todo[todo.fold == fold]
    if rows.empty:
        continue
    eb = make_eb(fold)
    for _, row in rows.iterrows():
        i += 1
        rec = pipeline.run_sample(row, eb, vlm, RUN_DIR, KB_MODE, KB_PARTS)
        print(f"[{i}/{len(todo)}] {rec['sample_id']} {fold:14s} {row.kind:8s} sections={rec.get('n_sections')} "
              f"flag={rec.get('flagged')} total={rec['latency_total']:.1f}s err={rec['run_error']}")
write_meta(RUN_DIR, {"finished": time.strftime("%Y-%m-%dT%H:%M:%S")})''')

md("""## 8. Tong hop

Bao cao 4 muc (SUMMARY, WHY THE ALERT, ATTACK ANALYSIS, RECOMMENDED RESPONSE). `lookup label = true` chi co nghia voi
mau da biet: nhan that cua mau zero-shot khong co trong tap R. `technique_consistent`: co tat = co neu ma technique cua
nhan; co bat (v8) = ma nao duoc neu cung thuoc technique cua tien le (chi de so sanh). `mitigations_valid`: co tat = chi chon trong G; co bat = khong chon G.""")
code('''res, lat = metrics.load_run(RUN_DIR)
res = res.merge(samples[["sample_id", "fold", "kind"]], on="sample_id", how="left")
for kind, g in res.groupby("kind"):
    print(kind); display(metrics.summary(g))
display(metrics.per_label(res))
display(metrics.latency_table(lat))''')

md("## 9. Dong goi ket qua (output + context)")
code('''zip_path = shutil.make_archive(RUN_DIR, "zip", RUN_DIR)
print(zip_path, f"{os.path.getsize(zip_path) / 1e6:.1f} MB")''')

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                               "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "vlm_run_wf.ipynb")
with open(os.path.abspath(out), "w", encoding="utf-8", newline="\n") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("->", os.path.abspath(out), len(C), "cell")
