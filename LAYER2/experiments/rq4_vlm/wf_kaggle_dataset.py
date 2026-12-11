"""
Dung thu muc Kaggle dataset cho notebook vlm_run_wf.ipynb (chay local MOT lan, sau build_kb.py va wf_prepare.py).
Notebook chay ca pipeline (Layer 1 walk-forward -> tra R -> KB -> VLM) bang pipeline.run_sample, giong vlm_run.ipynb,
nen dataset chua checkpoint, pool, KB store va ban chup ma (code chua commit nen khong clone duoc).

    UTS_WS=<workspace> UTS_DATA=<workspace>/LAYER2 python experiments/rq4_vlm/wf_kaggle_dataset.py [--out DIR]

<out> (mac dinh <UTS_DATA>/kaggle_upload/rq3-vlm-wf):
    samples.parquet, sample_plan.json                        70 mau (wf_prepare.py)
    wf/B1/artifacts/encoders/seed_0/S0/{scaler,ae}/          scaler + autoencoder           (UTS_WF_ROOT = <ds>/wf)
    wf/B1/artifacts/models/ae_xgb_mono_wf/S0/seed_0/<fold>/  model.ubj + meta.json   (fold trong wf_setup.RUN_FOLDS)
    pools/B1/seed_0/<fold>/                                  R_vlm_S0.npz (R = tan cong train+val: SHAP, nhan, gia tri tho), meta.json (tau, tau_zd)
    pools/B1/seed_0/benign_bounds_S0.json                    bien q0.1% / q99.9% cho dong [A#]
    code/UTS_URA/...                                         chi cac file notebook nap (CODE_FILES) + KB store
    MANIFEST.json                                            sha256 moi file, git HEAD, file chua commit, thu vien local
    README.txt
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wf_setup as W                                   # noqa: E402
from experiments import paths                          # noqa: E402

REPO = paths.LAYER2.parent                             # UTS_URA
# Module ma notebook nap (kiem bang sys.modules khi import duong chay), duong dan tuong doi theo REPO
CODE_FILES = [
    "LAYER2/config.py", "LAYER2/pipeline.py", "LAYER2/prompts.py", "LAYER2/metrics.py",
    "LAYER2/evidence/__init__.py", "LAYER2/evidence/build.py", "LAYER2/evidence/contrast.py",
    "LAYER2/gate/__init__.py", "LAYER2/gate/engine.py",
    "LAYER2/retrieval/__init__.py", "LAYER2/retrieval/store.py", "LAYER2/retrieval/novelty.py",
    "LAYER2/knowledge_base/__init__.py", "LAYER2/knowledge_base/retrieve.py", "LAYER2/knowledge_base/conditions.py",
    "LAYER2/knowledge_base/store/passages.jsonl", "LAYER2/knowledge_base/store/index.json",
    "LAYER2/utils/__init__.py", "LAYER2/utils/io.py", "LAYER2/utils/timing.py",
    "LAYER2/utils/plot_flow.py", "LAYER2/utils/plot_shap.py",
    "LAYER2/vlm/__init__.py", "LAYER2/vlm/runner.py",
    "LAYER2/experiments/paths.py", "LAYER2/experiments/rq4_vlm/wf_setup.py",
    "LAYER1/02_splits_improved/improved_config.py",
    "LAYER1/03_training_improved/common.py", "LAYER1/03_training_improved/data.py",
    "LAYER1/03_training_improved/encoders.py",
    "LAYER1/03_training/models/__init__.py", "LAYER1/03_training/models/autoencoder.py",
]
LIBS = ("xgboost", "sklearn", "shap", "torch", "numpy", "pandas", "joblib", "pyarrow", "matplotlib")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def checks():
    """Dung truoc khi chep neu dau vao chua san sang (KB cu, thieu R_x / tau_zd, model khac pool)."""
    store = REPO / "LAYER2" / "knowledge_base" / "store"
    idx = json.loads((store / "index.json").read_text(encoding="utf-8"))
    if idx.get("kb_sha256") != sha256(store / "passages.jsonl"):
        raise ValueError("index.json khong khop passages.jsonl: chay build_kb.py")
    if "protocol_iana_values" not in idx["profiles"].get(W.PROFILE, {}):
        raise ValueError(f"index.json chua co profile {W.PROFILE} moi: chay build_kb.py")
    for f in W.RUN_FOLDS:
        d = W.pool_dir(f)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if "R_vlm" not in meta or not (d / meta["R_vlm"]).exists():
            raise ValueError(f"{f}: chua co R_vlm / tau_zd: chay wf_prepare.py")
    s = pd.read_parquet(paths.OUT / W.RUN_DIR / "samples.parquet")
    if len(s) != 70 or s.sample_id.duplicated().any():
        raise ValueError(f"samples.parquet co {len(s)} dong")
    return idx["kb_sha256"], s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(paths.ARTIFACTS.parent / "kaggle_upload" / "rq3-vlm-wf"))
    a = ap.parse_args()
    out = Path(a.out)
    kb_sha, samples = checks()
    keep = (out / "dataset-metadata.json").read_bytes() if (out / "dataset-metadata.json").exists() else None
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    if keep is not None:                                  # giu metadata cua Kaggle dataset (id) qua cac lan dung
        (out / "dataset-metadata.json").write_bytes(keep)

    src_out = paths.OUT / W.RUN_DIR
    for n in ("samples.parquet", "sample_plan.json"):
        copy(src_out / n, out / n)

    art = W.WF_ROOT / W.SET / "artifacts"
    for name in ("scaler", "ae"):
        d = art / "encoders" / f"seed_{W.SEED}" / W.FS / name
        for p in d.iterdir():
            if p.is_file():
                copy(p, out / "wf" / W.SET / "artifacts" / p.relative_to(art))
    folds = {}
    for f in W.RUN_FOLDS:
        md = art / "models" / W.MODEL / W.FS / f"seed_{W.SEED}" / f
        for n in (W.MODEL_FILE, "meta.json"):
            copy(md / n, out / "wf" / W.SET / "artifacts" / (md / n).relative_to(art))
        pd_ = W.pool_dir(f)
        for n in (f"R_vlm_{W.FS}.npz", "meta.json"):
            copy(pd_ / n, out / "pools" / pd_.relative_to(W.POOLS) / n)
        meta = json.loads((pd_ / "meta.json").read_text(encoding="utf-8"))
        if sha256(md / W.MODEL_FILE) != meta["model_sha256"]:
            raise ValueError(f"{f}: {W.MODEL_FILE} khac model_sha256 cua pool")
        folds[f] = {"tau": meta["tau"], "tau_zd": meta["tau_zd"], "model_sha256": meta["model_sha256"]}
    bf = W.bounds_file()
    copy(bf, out / "pools" / bf.relative_to(W.POOLS))

    for rel in CODE_FILES:
        copy(REPO / rel, out / "code" / "UTS_URA" / rel)
    dirty = [ln[3:] for ln in git("status", "--porcelain", "--", *CODE_FILES).splitlines()]

    import importlib
    libs = {}
    for m in LIBS:
        try:
            libs[m] = importlib.import_module(m).__version__
        except Exception as e:                                # noqa: BLE001
            libs[m] = f"n/a ({type(e).__name__})"
    files = {str(p.relative_to(out)).replace("\\", "/"): sha256(p) for p in sorted(out.rglob("*"))
             if p.is_file() and p.name != "dataset-metadata.json"}
    manifest = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "set": W.SET, "seed": W.SEED, "feature_set": W.FS, "model": W.MODEL, "model_file": W.MODEL_FILE, "folds": folds,
                "kb_profile": W.PROFILE, "kb_sha256": kb_sha, "n_samples": len(samples),
                "by_kind": samples.kind.value_counts().to_dict(),
                "git_head": git("rev-parse", "HEAD"), "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "code_uncommitted": dirty, "local_libraries": libs, "files": files}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "README.txt").write_text(
        "RQ3 VLM run on the walk-forward Layer 1 (CSE-CIC-IDS2018 corrected, set B1, seed 0, S0, ae_xgb_mono_wf).\n"
        f"samples.parquet: {len(samples)} alerts ({manifest['by_kind']}), raw 83 columns, sample_id kn_## / zs_##.\n"
        f"One run set: {W.SET}, seed {W.SEED}, fold(s) {', '.join(W.RUN_FOLDS)}.\n"
        "wf/: scaler, autoencoder and the fold XGBoost model; pools/: reference set R (SHAP, raw values, tau, tau_zd)\n"
        "and benign bounds; code/: snapshot of the code the notebook imports, incl. the KB store.\n"
        "MANIFEST.json: sha256 of every file, git HEAD and the code files with uncommitted changes.\n",
        encoding="utf-8")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"-> {out} ({size / 1e6:.1f} MB, {len(files)} file); code chua commit: {len(dirty)} file")


if __name__ == "__main__":
    main()
