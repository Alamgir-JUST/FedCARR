# FedCARR: Reputation-Weighted Robust Federated Learning for Imbalanced Drone Intrusion Detection

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Official implementation of the paper
**"Reputation-Weighted Robust Federated Learning for Imbalanced Drone Intrusion Detection, and the Probe-Optimal Adversary that Defeats the Defense Class."**

**FedCARR** (Class-Aware **R**eputation-weighted **R**obust aggregation) is a federated-learning defense for drone intrusion detection that resolves the *imbalance–robustness tension*: under non-IID data, the honest client holding a rare (security-critical) attack class produces an update that geometry-based robust aggregators discard as an outlier. FedCARR instead scores each client update by its **behavior on a small balanced validation probe**, keeping honest rare-class updates while suppressing poisoning.

This repository also provides the **probe-optimal white-box adversary** that defeats *every* evaluated defense, and the analysis showing why geometric collusion detection fails under non-IID heterogeneity.

---

## Highlights

- **FedCARR** aggregation: federated-native Balanced-Softmax loss + reputation-weighted aggregation on a balanced probe.
- Strong baselines: **FedAvg**, **coordinate-wise Trimmed Mean**, **Krum**.
- Hardened variants: **FedCARR+G / +C / +CR** (collusion-aware exclusion).
- Adversary ladder **T0–T3**: non-adaptive random-flip, stealthy **ALIE** (strength sweep), surrogate/white-box probe-aware, and gradient-based **probe-optimal** attacks.
- Realistic evaluation: **Dirichlet non-IID** partitioning, **5-seed** protocol, paired *t*-tests, Cohen's *d*, and all paper figures/tables reproducible from source.

---

## Method at a glance

Each round:
1. **Local training** with Balanced-Softmax (global prior assembled from DP-protected per-client class counts).
2. **Reputation scoring**: the server evaluates each client update on a balanced probe `V`, weighting rare classes by the inverse prior.
3. **Blended aggregation**: `alpha = beta * reputation + (1 - beta) * sample_size`, with the recommended `beta = 0.75`.

The key property: an honest rare-class update earns high reputation **even when it is a geometric outlier**, while a poisoning update earns low reputation and is suppressed.

---

## Repository structure

```
FedCARR/
├── README.md
├── requirements.txt
├── LICENSE
├── data/                     # place ISOT CSVs here (not tracked by git)
├── notebooks/
│   └── FedCARR_full.ipynb     # complete, runnable pipeline (Colab-ready)
├── fedcarr/
│   ├── preprocess.py          # sanitize, train-only standardize, encode
│   ├── partition.py           # Dirichlet non-IID split + balanced probe
│   ├── models.py              # MLP classifier + Balanced-Softmax loss
│   ├── aggregators.py         # FedAvg, TrimmedMean, Krum, FedCARR(+G/+C/+CR)
│   ├── attacks.py             # random-flip, ALIE, probe-optimal adversaries
│   ├── train.py               # federated training loop + evaluation
│   ├── metrics.py             # minority recall, macro-F1, malicious weight share
│   └── figures.py             # figure/table generation
├── experiments/
│   ├── run_alie_sweep.py      # headline ALIE strength sweep (Table/Fig)
│   ├── run_blend_ablation.py  # blend ablation (selects beta = 0.75)
│   ├── run_adaptive.py        # probe-aware adversary ladder (T1–T2)
│   ├── run_probe_optimal.py   # probe-optimal attack + lambda sweep (T3)
│   └── run_defense_matrix.py  # ALIE vs probe-optimal across all defenses
└── figures/                   # generated outputs (PNG, 300 dpi)
```

> The full pipeline is also provided as a single Colab notebook
> (`notebooks/FedCARR_full.ipynb`) for reviewers who prefer a one-file run.

---

## Installation

```bash
git clone https://github.com/Alamgir-JUST/FedCARR.git
cd FedCARR
pip install -r requirements.txt
```

**`requirements.txt`**
```
torch>=2.1
numpy>=1.24
pandas>=2.0
scikit-learn>=1.3
scipy>=1.10
matplotlib>=3.7
```

CPU is sufficient; the model is lightweight (~17K parameters). A GPU speeds up the heavier adaptive-attack sweeps.

---

## Dataset

We use the **ISOT Drone Anomaly Detection Dataset** (Chen et al., FPS 2024):

- Download: <https://onlineacademiccommunity.uvic.ca/isot/2024/12/05/drone-datasets/>
- Archive password: `drone`
- Place the extracted CSV(s) in `data/`.

We adopt a **ten-class formulation** (benign + nine attack categories). After cleaning, the corpus has **301,555 flows × 62 numerical features**, with an imbalance ratio of **19.9:1**. The four rarest, security-critical attacks — *password cracking (C2), payload manipulation (C6), replay (C7), unauthorized UDP (C8)* — form the **minority set** on which we report recall.

| Class | Attack | Count | Share |
|------:|--------|------:|------:|
| C0 | Benign | 89,648 | 29.73% |
| C9 | Injection | 77,226 | 25.61% |
| C1 | DoS | 71,898 | 23.84% |
| C5 | MITM | 23,122 | 7.67% |
| C3 | Video interception | 9,732 | 3.23% |
| C4 | IP spoofing | 8,218 | 2.73% |
| **C6** | **Payload manipulation** | 6,099 | 2.02% |
| **C7** | **Replay** | 5,859 | 1.94% |
| **C8** | **Unauthorized UDP** | 5,011 | 1.66% |
| **C2** | **Password cracking** | 4,742 | 1.57% |

---

## Quick start

```python
from fedcarr.preprocess import load_and_preprocess
from fedcarr.partition  import dirichlet_partition, build_probe
from fedcarr.train      import run_federated
from fedcarr.aggregators import agg_fedcarr

df = load_and_preprocess("data/")                    # clean, scale, encode
clients, probe, test = dirichlet_partition(df, K=10, alpha=0.3, seed=42)

result = run_federated(
    aggregator=agg_fedcarr, clients=clients, probe=probe, test=test,
    rounds=30, temp=10.0, blend=0.75,                # FedCARR defaults
)
print(result["minority_recall"], result["macro_f1"])
```

---

## Reproducing the paper

| Experiment | Script | Produces |
|---|---|---|
| ALIE strength sweep (headline) | `run_alie_sweep.py` | Table 1, advantage-vs-strength figure |
| Blend ablation (selects β=0.75) | `run_blend_ablation.py` | blend ablation table + figure |
| Probe-aware ladder (T1–T2) | `run_adaptive.py` | adversary-ladder table |
| Probe-optimal attack (T3) | `run_probe_optimal.py` | λ-sweep table |
| Defense-class matrix | `run_defense_matrix.py` | ALIE vs probe-optimal table |
| All mechanism figures | `fedcarr/figures.py` | per-class heatmap, reputation heatmap, weight separation, confusion matrices, convergence/spread, cosine confound |

All experiments use seeds `{42, 7, 123, 2024, 99}` and report mean ± std with paired *t*-tests and Cohen's *d*.

### Key hyperparameters

| Group | Setting |
|---|---|
| Clients / non-IID | K = 10, Dirichlet α = 0.3 |
| Rounds / local epochs | 30 (main), 10–15 (adaptive) / 2 |
| Model | MLP [128, 64], BN, dropout 0.2 (~17,354 params) |
| Optimizer / lr / batch | Adam / 1e-3 / 256 |
| FedCARR | temperature τ = 10, blend β = 0.75, probe 200/class |
| Baselines | TrimmedMean trim = 0.20, Krum m = #malicious |
| Attacks | 4/10 malicious; ALIE z-scale {1,2,3}; probe-opt λ {0,0.5,1,2}, J = 25 steps |

---

## Headline results (minority-class recall, ALIE z≈1.29, β=0.75, 5 seeds)

| Method | Minority recall | Probe-optimal (λ=0.5) |
|---|---:|---:|
| FedAvg | 0.184 ± 0.229 | 0.000 |
| Krum | 0.000 ± 0.000 | 0.000 |
| TrimmedMean | 0.455 ± 0.237 | 0.000 |
| **FedCARR** | **0.770 ± 0.024** | 0.000 |

FedCARR significantly outperforms all baselines under stealthy collusion (paired *t*-test, p < 0.05), with the advantage growing as the attack strengthens. Under the **probe-optimal** white-box adversary, **every** defense collapses to 0.000, establishing a defense-class vulnerability (see paper, Sec. on the defense-class result).

---

## Citation

If you use this code or findings, please cite:

```bibtex
@article{fedcarr2026,
  title   = {Reputation-Weighted Robust Federated Learning for Imbalanced
             Drone Intrusion Detection, and the Probe-Optimal Adversary
             that Defeats the Defense Class},
  author  = {Mohamad Khairi Ishak, Md. Alamgir Hossain, Rana Junaid},
  journal = {Journal of King Saud University -- Computer and Information Sciences},
  year    = {2026}
}
```

Please also cite the dataset:

```bibtex
@inproceedings{chen2024isot,
  title     = {Drone Anomaly Detection: Dataset and Unsupervised Machine Learning},
  author    = {Chen, Zhao and Traor{\'e}, Issa and Mamun, Mohammad and Saad, Sherif},
  booktitle = {Int. Symp. Foundations and Practice of Security (FPS)},
  year      = {2024}
}
```

---

## License

Released under the MIT License. See [LICENSE](LICENSE).

## Acknowledgment

AI-assisted tools (Claude, Opus 4.8, Anthropic) were used to assist with manuscript drafting and language improvement; all content and code were reviewed and verified by the authors.

## Contact

Maintainer: **[Md. Alamgir Hossain]** — [alamgir.cse14.just@gmail.com] — [Alamgir-JUST](https://github.com/Alamgir-JUST)
