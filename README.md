# XAI-NIDS: Explainable AI Network Intrusion Detection System

An end-to-end, **leakage-controlled** **Network Intrusion Detection System (NIDS)** combining **XGBoost** classification, **TreeSHAP** explainability, **MITRE ATT&CK** threat mapping, **Kolmogorov-Smirnov drift detection**, a **FastAPI** inference microservice, and a **Streamlit SOC Analyst Console**.

---

## Reproducibility & Experimental Setup

- **Dataset:** [NF-UNSW-NB15-v2](https://staff.itee.uq.edu.au/marius/NIDS_datasets/) (`NF-UNSW-NB15-V2.parquet`, NetFlow v9 feature set derived from the UNSW-NB15 cyber-range dataset).
- **Leakage Controls & Preprocessing (`src/data/prepare_data.py`):**
  - Dropped topology identifiers (`IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_SRC_PORT`) and `DNS_QUERY_ID`.
  - Removed `NaN`/`Inf` rows and deduplicated **1.12M+ exact duplicate rows** prior to splitting so identical flows never appear across train and test sets *(see Limitations for near-duplicate and temporal split caveats)*.
- **Train / Validation / Test Splits:**
  - Stratified **80% / 20%** split (`random_state=42`) on known traffic (`691,104` training flows; `172,776` known test flows), with `Backdoor` (`717` flows) held out for primary zero-day testing (`19.25:1` benign-to-attack ratio in training).
  - For threshold selection (`src/models/eval_thresholds_and_multiclass.py`), `train.parquet` was split **80% / 20%** (`sub_train_df` / `val_df`, `random_state=42`, stratified by attack family), a separate XGBoost model was trained strictly on `sub_train_df`, and the F1-maximizing threshold (`0.9415`) was selected on the unseen `val_df` partition—leaving `test_known.parquet` completely untouched.
- **Model & Serving Artifacts (`src/models/train_and_eval.py`):**
  - `XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=19.25, tree_method="hist", random_state=42)` (all hyperparameters fixed *a priori* without test-set tuning).
  - **Served Model:** Both the **FastAPI inference service (`src/api/main.py`)** and the **Streamlit SOC Console (`dashboard/app.py`)** load and serve the primary **39-feature model** (`models/xgb_nids.json`) at operational decision score threshold `0.50` *(uncalibrated score threshold; see Section 4)*.

---

## Benchmark Results

### 1. Known Traffic Evaluation & Confusion Matrix (`reports/eval_metrics.json`)

| Evaluation Metric | Result | Operational Interpretation |
| :--- | :---: | :--- |
| **PR-AUC** | **0.9708** | Precision-recall area under 19.25:1 class imbalance |
| **Attack Precision** | **0.8474** | `8,520` true attacks out of `10,054` alerts (~1 in 6.5 alerts is a false alarm) |
| **Attack Recall** | **0.9988** | `8,520` caught out of `8,530` actual attack flows (`10` missed) |
| **Attack F1-Score** | **0.9169** | Harmonic mean of attack precision and recall |
| **False Positive Rate (FPR)** | **0.9340%** | `1,534` false alarms across `164,246` benign flows |

**Confusion Matrix (`172,776` known test flows):**

| | Predicted Benign (`0`) | Predicted Attack (`1`) |
| :--- | :---: | :---: |
| **Actual Benign (`0`)** | **162,712** (TN) | **1,534** (FP) |
| **Actual Attack (`1`)** | **10** (FN) | **8,520** (TP) |

**Per-Attack-Family Recall Breakdown (Binary Detector on Known Test Split):**

Because the primary detector performs binary classification (`Benign` vs. `Attack`), false positives are predicted simply as `Attack` rather than assigned to a specific attack family; therefore, only per-family **recall** is defined on the binary model *(see Section 5 for per-family Precision and F1 via a 9-class diagnostic model)*.

| Traffic / Attack Family | Test Samples | Flagged as Attack | Metric | Score |
| :--- | :---: | :---: | :--- | :---: |
| **Benign** | 164,246 | 1,534 | True Negative Rate | **99.07%** |
| **Analysis** | 152 | 152 | Recall (Caught) | **100.00%** |
| **DoS** | 770 | 770 | Recall (Caught) | **100.00%** |
| **Exploits** | 4,746 | 4,745 | Recall (Caught) | **99.98%** |
| **Fuzzers** | 1,481 | 1,472 | Recall (Caught) | **99.39%** |
| **Generic** | 853 | 853 | Recall (Caught) | **100.00%** |
| **Reconnaissance** | 229 | 229 | Recall (Caught) | **100.00%** |
| **Shellcode** | 285 | 285 | Recall (Caught) | **100.00%** |
| **Worms** | 14 | 14 | Recall (Caught) | **100.00%** |

---

### 2. XAI-Driven TTL Ablation & Behavioral Feature Attribution (`src/models/ablate_ttl.py`)

Using native C++ TreeSHAP attributions (`pred_contribs=True`), explainability analysis revealed that synthetic testbed TTL values (`MIN_TTL`, `MAX_TTL`, `DNS_TTL_ANSWER`) strongly influenced predictions—highlighting how XAI surfaces lab-topology artifacts that aggregate accuracy metrics miss. *(Note: SHAP measures model feature attribution, not causal root cause.)*

To quantify how much performance depended on TTL artifacts versus genuine behavioral flow features, the model was retrained from scratch with all 3 TTL columns removed (`39 -> 36` features):

| Metric | Full Model (39 Features, With TTL) | TTL-Ablated Model (36 Features, No TTL) | Delta |
| :--- | :---: | :---: | :---: |
| **PR-AUC** | 0.9708 | 0.9689 | `-0.0019` |
| **Attack Precision** | 0.8474 | 0.8422 | `-0.0052` |
| **Attack Recall** | 0.9988 | 0.9991 | `+0.0003` |
| **Attack F1-Score** | 0.9169 | 0.9139 | `-0.0030` |
| **False Positive Rate** | 0.93% | 0.97% | `+0.04%` |
| **Zero-Day Backdoor Recall**\* | 100.00% | 99.72% | `-0.28%` |

*\*Note: Section 2 (`ablate_ttl.py`) trains on all `train.parquet` benign flows (`100%` of known training benigns), whereas the LOAO benchmark in Section 3 (`eval_zeroday.py`) trains on the 80% benign subset so held-out FPR can be evaluated on unseen benign flows (`99.58%` Backdoor recall).*

Removing TTL features causes only a `-0.0030` F1 shift. Computing global mean `|TreeSHAP|` attributions across `10,000` test flows on the 36-feature ablated model (`reports/shap_summary.png`) confirms that packet-size bounds, TCP control flags, window sizes, and byte volumes drive detection:

![Top Behavioral Flow Drivers (TTL-Ablated 36-Feature Model)](reports/shap_summary.png)

| Rank | Feature | Mean `\|TreeSHAP\|` (Log-Odds) | Behavioral Signal |
| :---: | :--- | :---: | :--- |
| 1 | `MIN_IP_PKT_LEN` | `4.5989` | Minimum IP packet length in flow |
| 2 | `SERVER_TCP_FLAGS` | `3.2247` | Cumulative server-side TCP flag bitmask |
| 3 | `TCP_WIN_MAX_IN` | `1.4098` | Maximum inbound TCP receive window |
| 4 | `SHORTEST_FLOW_PKT` | `0.6408` | Shortest observed packet payload/frame |
| 5 | `L4_DST_PORT` | `0.3557` | Destination service port |
| 6 | `TCP_WIN_MAX_OUT` | `0.3292` | Maximum outbound TCP receive window |
| 7 | `DNS_QUERY_TYPE` | `0.2895` | DNS record query type |
| 8 | `OUT_BYTES` | `0.2654` | Outbound response byte volume |
| 9 | `NUM_PKTS_UP_TO_128_BYTES` | `0.2106` | Small-packet histogram count (`<=128B`) |
| 10 | `TCP_FLAGS` | `0.1651` | Overall flow TCP flag bitmask |

---

### 3. Leave-One-Attack-Family-Out (LOAO) Zero-Day Benchmark (`src/models/eval_zeroday.py`)

To test cross-family generalization without cherry-picking a single held-out class, each of the **9 attack families** was held out 100% from training in turn (`Training Benign + remaining 8 families` used for training), and evaluated on both the unseen attack family and the held-out `Benign` test split (`164,246` flows). Both the primary **39-feature set** (`reports/zeroday_loao.json`) and the **36-feature TTL-ablated set** (`reports/readme_evidence.json`) were evaluated:

| Held-Out Attack Family | Unseen Flows | Recall (39-Feat, With TTL) | Benign FPR (39-Feat) | Recall (36-Feat, No TTL) | Benign FPR (36-Feat) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Backdoor** | 717 | **100.00%** (`717`) | 0.95% | **99.58%** (`714`) | 0.99% |
| **Shellcode** | 1,427 | **100.00%** (`1,427`) | 0.94% | **90.05%** (`1,285`) | 0.98% |
| **Worms** | 69 | **100.00%** (`69`) | 0.94% | **100.00%** (`69`) | 1.00% |
| **Reconnaissance** | 1,143 | **99.91%** (`1,142`) | 0.94% | **99.91%** (`1,142`) | 0.99% |
| **Generic** | 4,264 | **99.41%** (`4,239`) | 0.94% | **99.39%** (`4,238`) | 0.98% |
| **Analysis** | 762 | **99.08%** (`755`) | 0.94% | **99.21%** (`756`) | 1.00% |
| **DoS** | 3,848 | **98.96%** (`3,808`) | 0.94% | **98.54%** (`3,792`) | 0.98% |
| **Exploits** | 23,733 | **86.72%** (`20,582`) | 0.93% | **87.14%** (`20,682`) | 0.98% |
| **Fuzzers** | 7,405 | **21.32%** (`1,579`) | 0.49% | **21.59%** (`1,599`) | 0.53% |
| **Macro Mean (Equal weight per family)** | — | **89.49%** | **0.89%** | **88.38%** | **0.94%** |
| **Pooled Micro Recall (Flow-weighted)** | **43,368** | **79.13%** (`34,318`) | **0.89%** | **79.04%** (`34,277`) | **0.94%** |

*Note on aggregation, TTL effect, & fold sensitivity:* Because rare families like `Worms` (`69` flows) carry equal weight to high-volume families like `Exploits` (`23,733` flows) in the **89.49% macro mean**, flow-weighted **pooled recall is 79.13%** (`34,318 / 43,368`). Removing TTL across all 9 LOAO folds keeps pooled zero-day recall virtually unchanged (`79.13% -> 79.04%`), though unseen `Shellcode` recall drops from `100.00%` to `90.05%`. Zero-day folds train on the 80% benign split so held-out FPR is measured on unseen benign flows (`0.49%–0.95%`); this slightly changes `scale_pos_weight` per fold, and `Exploits`/`Fuzzers` recall is sensitive to it. Across 3 random seeds (`42, 123, 2024`; `reports/zeroday_stability.json`), unseen `Exploits` recall ranges from **85.83% to 86.72%** and `Fuzzers` recall ranges from **21.32% to 22.69%**, consistent with the hypothesis that malformed application-layer probes overlap closely with benign edge-case sessions at the NetFlow metadata level when no fuzzing examples appear in training.

---

### 4. Threshold Sensitivity, Uncalibrated Scores & PR Curve (`reports/pr_curve.png`)

![Precision-Recall Curve](reports/pr_curve.png)

Because training uses `scale_pos_weight=19.25` to counter class imbalance, output scores are shifted upward and are **uncalibrated** (a score of `0.50` does *not* represent a 50% posterior probability of attack; post-hoc calibration such as Platt scaling or isotonic regression would be required if calibrated risk probabilities were needed).

Threshold selection was evaluated by training on the **80% `sub_train_df` partition** of `train.parquet` (`random_state=42`) and selecting the F1-maximizing cutoff on the held-out **20% `val_df` partition**, yielding **`0.9415`** (`Val F1 = 0.9416`). Evaluating operating points on `test_known.parquet` shows the trade-off between missed attacks (`FN`) and analyst alert noise (`FP`):

| Score Threshold | Precision | Recall | Attack F1 | FPR | False Alarms (`FP`) | Missed Attacks (`FN`) | Operating Profile |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`0.3000`** | 0.8433 | 0.9996 | 0.9148 | 0.97% | 1,585 | 3 | Maximum sensitivity (near-zero misses) |
| **`0.5000`** *(Default)* | 0.8474 | 0.9988 | 0.9169 | 0.93% | 1,534 | 10 | **High-recall SOC triage** (~1 in 6.5 alerts is FP) |
| **`0.7000`** | 0.8519 | 0.9962 | 0.9185 | 0.90% | 1,477 | 32 | Balanced high-recall operating point |
| **`0.8500`** | 0.8636 | 0.9889 | 0.9220 | 0.81% | 1,332 | 95 | Reduced alert volume |
| **`0.9415`** *(Val-Optimal F1)* | 0.9138 | 0.9525 | 0.9328 | 0.47% | 766 | 405 | Cuts false alarms by 50%, misses 405 attacks |

---

### 5. 9-Class Diagnostic: Per-Family Precision & F1 (`reports/threshold_and_multiclass.json`)

To measure per-family Precision and F1 directly across the 9 classes present in known traffic (`Benign` + 8 attack families, excluding held-out `Backdoor`), a **9-class XGBoost diagnostic model** was trained with identical hyperparameters:

| Class / Attack Family | Precision | Recall | F1-Score | Test Support |
| :--- | :---: | :---: | :---: | :---: |
| **Benign** | 0.9960 | 0.9962 | **0.9961** | 164,246 |
| **Shellcode** | 0.9474 | 0.9474 | **0.9474** | 285 |
| **Exploits** | 0.8519 | 0.9176 | **0.8835** | 4,746 |
| **Generic** | 0.8765 | 0.7819 | **0.8265** | 853 |
| **Fuzzers** | 0.7223 | 0.7623 | **0.7418** | 1,481 |
| **Worms** | 0.7778 | 0.5000 | **0.6087** | 14 |
| **DoS** | 0.6390 | 0.3195 | **0.4260** | 770 |
| **Reconnaissance** | 0.1918 | 0.1834 | **0.1875** | 229 |
| **Analysis** | 0.0238 | 0.0263 | **0.0250** | 152 |
| **Macro Average** | **0.6696** | **0.6038** | **0.6269** | 172,776 |

Fine-grained 9-class separation degrades on low-volume reconnaissance/analysis flows (`F1 = 0.025–0.188`) due to flow-metadata overlap with `Exploits` and benign edge cases—validating the design choice of **binary intrusion detection + TreeSHAP + MITRE ATT&CK rule mapping**.

---

### 6. Sample SOC Alert Output, MITRE ATT&CK Mapping & KS Drift Detection

#### A. Explainable SOC Alert & Rule-Based MITRE ATT&CK Mapping (`src/explainability/explain_alerts.py`)

This sample output is generated by the **39-feature production model** served by the FastAPI endpoint (`src/api/main.py`) and Streamlit console (`dashboard/app.py`). Positive TreeSHAP feature drivers are mapped via heuristic SOC rules (`FEATURE_TRANSLATIONS`) to plain-English explanations and MITRE ATT&CK tactics—also illustrating how `MIN_TTL`/`MAX_TTL` act as a cyber-range testbed artifact when present (see Section 2 for the 36-feature TTL-ablated model):

```text
Alert #2 [KNOWN ATTACK | Ground Truth: Exploits]
  Score        : 0.9990 (Flagged: MALICIOUS, uncalibrated)
  MITRE Tactics: Defense Evasion (TA0005), Initial Access (TA0001) / Lateral Movement (TA0008)
  Top Drivers  :
    - MIN_TTL = 62 (+3.53 risk impact) -> Unusual packet Time-To-Live (TTL), suggesting spoofed packets or non-standard OS/tooling
    - MAX_TTL = 63 (+0.92 risk impact) -> Abnormal maximum TTL hop count across flow packets
    - L4_DST_PORT = 25 (+0.53 risk impact) -> Targeted destination port associated with vulnerable or administrative services
```

#### B. Two-Sample Kolmogorov-Smirnov (KS) Covariate Drift Output (`reports/readme_evidence.json`)

The drift monitor (`scipy.stats.ks_2samp`, integrated into Tab 2 of `dashboard/app.py`) compares incoming/unseen feature distributions against the training baseline (`KS > 0.10` and `p < 0.01`) to alert analysts when traffic distributions shift:

| Monitored Feature | KS Statistic (`Train` vs. `Zero-Day Backdoor`) | *p*-value | Drift Flagged |
| :--- | :---: | :---: | :---: |
| `MIN_IP_PKT_LEN` | `0.9278` | `< 1e-300` | `True` |
| `L4_DST_PORT` | `0.6968` | `< 1e-300` | `True` |
| `SERVER_TCP_FLAGS` | `0.6923` | `< 1e-300` | `True` |
| `SHORTEST_FLOW_PKT` | `0.5956` | `5.25e-243` | `True` |
| `TCP_WIN_MAX_IN` | `0.5954` | `8.84e-243` | `True` |
| `TCP_WIN_MAX_OUT` | `0.4610` | `9.72e-140` | `True` |

---

## Limitations & Real-World Caveats

- **Leakage-Controlled vs. Strict Temporal Splits:** While exact duplicates (`1.12M+` rows) and IP/source-port identifiers were removed before splitting, stratified random splitting does not account for near-duplicate flow bursts or chronological ordering; temporal/host-grouped splitting is the next validation step for production deployment.
- **Uncalibrated Probabilities:** `scale_pos_weight=19.25` shifts raw predicted scores upward; post-hoc calibration (Platt/isotonic) is required before treating model outputs as calibrated probabilities.
- **Synthetic & Dated Benchmark Data:** UNSW-NB15 was generated in a 2015 IXIA PerfectStorm cyber-range testbed, which differs from modern enterprise TLS 1.3/QUIC traffic mixes.
- **Throughput Constraints:** Python-based Scapy `.pcap` parsing is intended for offline/triage captures; high-throughput line-rate deployment requires C/C++ flow exporters such as Zeek or Suricata.

---

## Quickstart

> **Fresh-Clone Note:** The full `NF-UNSW-NB15-V2.parquet` dataset is gitignored. Download it to `data/raw/NF-UNSW-NB15-V2.parquet` to rerun training. For out-of-the-box tests, Docker, and dashboard previews, `dashboard/app.py` automatically falls back to tracked sample files in `data/sample/`.

```bash
pip install -r requirements.txt
python src/data/prepare_data.py
python src/models/train_and_eval.py
python src/models/ablate_ttl.py
python src/models/eval_zeroday.py
python src/models/eval_zeroday_stability.py
python src/models/eval_thresholds_and_multiclass.py
python src/models/generate_readme_artifacts.py
python src/explainability/explain_alerts.py
pytest -v
streamlit run dashboard/app.py
uvicorn src.api.main:app --reload
```

## Raw Packet Capture (.pcap) Ingestion

> **Disclaimer:** Offline `.pcap` parsing via Scapy extracts a subset of NetFlow v9 fields and is intended for demonstration/triage only?its verdicts are **not** benchmark-equivalent to the 39-feature `NF-UNSW-NB15-v2` evaluation.

```bash
python src/ingestion/pcap_parser.py
```


