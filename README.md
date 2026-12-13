# ZETA

Code of the paper *ZETA: Real-time zero-day explainable NIDS with SHAP-guided retrieval and VLM threat analysis*.

ZETA has two layers. Layer 1 scores every network flow with XGBoost on 83 flow features plus the latent vector and the
reconstruction error of an autoencoder trained on benign traffic (AE-XGBoost). Layer 2 runs on alerts only: it looks up the
alert's SHAP vector among known attacks, marks alerts without a close precedent, collects ATT&CK passages, and has a
vision-language model write a report that cites this evidence.

The repository holds the code. Data splits, checkpoints, scores, SHAP vectors and reports are in a separate folder,
`ZETA_artifacts` (6.6 GB): [TODO: download link].

## Repository

```
UTS_URA/
├── zeta_paths.py                 every input and output location, set by environment variables
├── requirements.txt
├── LAYER1/                       detection
│   ├── data_prep/                corrected CSE-CIC-IDS2018 -> benign sets B1-B3, attack splits (Tables 3 and 4)
│   ├── models/                   autoencoder and mixture of Deep SVDD spheres
│   ├── training/                 XGBoost, AE-XGBoost, SVDD-XGBoost, Random Forest
│   ├── baselines/                KNN and CLAD training; scoring of LightGBM, SVM, Deep SVDD and OptIForest
│   └── evaluation/               Table 5 and Figure 6
└── LAYER2/                       explanation of alerts
    ├── config.py                 settings used in the paper
    ├── layer1_engine.py          one AE-XGBoost checkpoint: score and exact TreeSHAP
    ├── retrieval/                reference lookup: label, novelty score, flag
    ├── knowledge_base/           passages on ATT&CK, flow features, protocols and ports; see its README
    ├── evidence/, utils/         evidence of one alert: contrast table and five images
    ├── prompts.py                prompt templates and report parser
    ├── vlm/                      Qwen3-VL-32B-Instruct
    ├── pipeline.py               one alert from flow to report
    ├── tests/
    └── experiments/
        ├── rq2_retrieval/        Table 6 and Figure 7
        └── rq3_reports/          Tables 7 and 8
```

## Setup

Python 3.11.

```bash
pip install -r requirements.txt
export ZETA_ARTIFACTS=/path/to/ZETA_artifacts      # default: the folder ZETA_artifacts next to this repository
```

Results are written to `results/` (`ZETA_OUT`). The other variables are described in `zeta_paths.py`.

## Tables and figures

These scripts read the released artifacts and print the numbers of the paper. None of them needs a GPU.

| Paper | Command | Reads |
|---|---|---|
| Table 5 | `python LAYER1/evaluation/table_layer1.py` | detector scores |
| Figure 6 | `python LAYER1/evaluation/fig_sensitivity.py` | detector scores |
| Table 6 | `python LAYER2/experiments/rq2_retrieval/table_retrieval.py` (about 20 min) | reference sets |
| Figure 7 | `python LAYER2/experiments/rq2_retrieval/fig_tsne.py` | reference sets |
| Table 7 | `python LAYER2/experiments/rq3_reports/table_reports.py` | judge ratings |
| Table 8 | `python LAYER2/experiments/rq3_reports/table_latency.py` | measured times |

The positions of the points in Figure 7 change slightly with the version of scikit-learn.

## Running the experiments again

Each step reads the output of the step before it. With the released artifacts in place, any step can be run on its own.

**1. Data.** Download `CSECICIDS2018_improved.zip` from the
[dataset page](https://intrusion-detection.distrinet-research.be/CNS2022/CSECICIDS2018.html) of Liu et al. (2022).

```bash
export ZETA_RAW_ZIP=/path/to/CSECICIDS2018_improved.zip
export ZETA_WF_DATA=/path/to/new_splits            # keeps the released splits untouched
cd LAYER1/data_prep
python 01_count_labels.py && python 02_build_attack_pool.py && python 03_split_attacks.py && python 04_build_walkforward.py
```

**2. Detectors.** One model is trained for each benign set, seed and withheld campaign: 3 × 3 × 7 = 63 runs per detector.

```bash
export ZETA_LAYER1=/path/to/new_models
for SET in B1 B2 B3; do python LAYER1/training/train_detectors.py $SET; done
```

The encoders and XGBoost run on the CPU, XGBoost with two threads: its row sampling depends on the number of threads. With the
library versions of `requirements.txt`, the run B1, seed 0, *Web* gives the same trees and scores as the released XGBoost, AE-XGBoost and
SVDD-XGBoost models.

**3. Baselines.** `train_knn.py` and `train_clad.py` train and score these two baselines; both need a CUDA GPU. For LightGBM,
SVM, Deep SVDD and OptIForest the repository has the checkpoints and the scoring code, but not the training scripts:

```bash
python LAYER1/baselines/score_checkpoints.py --models lightgbm svm deep_svdd
OPTIFOREST_DIR=/path/to/OptIForest python LAYER1/baselines/score_checkpoints.py --models optiforest
```

Existing score files are skipped. OptIForest needs its [official code](https://github.com/xiagll/OptIForest).

**4. Retrieval.** `bash LAYER2/experiments/rq2_retrieval/run_all.sh` computes the SHAP vectors and novelty scores of all 63 runs,
about 10 minutes each on a laptop CPU.

**5. Reports.** In `LAYER2/experiments/rq3_reports/`:

```bash
python 01_prepare_alerts.py                        # 70 alerts, their reference set and the novelty threshold
python 02_build_evidence.py --check                # evidence, images and prompts; compares the prompts with the released run
modal run 03_run_vlm_modal.py                      # reports, on one A100 80 GB at modal.com
GEMINI_API_KEY=... python 04_judge_reports.py      # faithfulness and groundedness, Gemini 3.5 Flash-Lite
python measure_cpu_latency.py                      # time of Layer 1 and TreeSHAP for one flow
```

Steps 3 and 4 call paid services. Judge ratings can change between runs; the ratings behind Table 7 are in the artifacts.

**Tests.** `python LAYER2/tests/test_layer2.py` and `python LAYER2/knowledge_base/tests/test_retrieve.py`.

## Artifacts

`<set>` is B1, B2 or B3, `<s>` the seed (0-2), `<campaign>` the withheld campaign. `S0` is the set of 83 features.

```
ZETA_artifacts/
├── data/wf2018/                  splits.json, <set>/benign_{train,val,test}.parquet, attacks/attack_{train,val,all}.parquet
├── layer1/<set>/
│   ├── encoders/seed_<s>/S0/     scaler, autoencoder, SVDD spheres
│   ├── models/<model>/S0/seed_<s>/<campaign>/      model.ubj or model.joblib, meta.json
│   └── scores/<model>/S0/seed_<s>/<campaign>.npz
├── baselines/
│   ├── checkpoints/<model>/<set>/
│   └── scores/<model>/<set>/seed_<s>/<campaign>.npz
├── reference_sets/<set>/seed_<s>/<campaign>/
│   ├── ae_xgb_S0.npz             SHAP vectors of the reference attacks, the known alerts and the withheld alerts
│   └── novelty_scores_S0.npz
└── results/
    ├── rq3_reports/<alert>/      evidence, prompt and report of each of the 70 alerts
    ├── rq3_judge/                ratings of every claim and sentence
    └── rq3_latency/
```

The `.pkl` and `.joblib` files run code when they are loaded. Load only the copies published with the paper.

## License and citation

[TODO: license]

[TODO: BibTeX entry]
