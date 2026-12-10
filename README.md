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
  - A dedicated **20% validation split** carved strictly from `train.parquet` (`random_state=42`) was used for threshold sensitivity analysis, leaving `test_known.parquet` completely untouched during selection.
- **Model & Hyperparameters (`src/models/train_and_eval.py`):**
  - `XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=19.25, tree_method="hist", random_state=42)` (all hyperparameters fixed *a priori* without test-set tuning).
  - Operational decision score threshold: `0.50` *(uncalibrated score threshold; see Section 4)*.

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

Because the primary detector performs binary classification (`Benign` vs. `Attack`), false positives are predicted simply as `Attack` rather than assigned to a specific attack family; therefore, only per-family **recall** is defined on the binary model *(see Section 5 for per-family Precision and F1 via a 10-class diagnostic model)*.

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

### 2. XAI-Driven TTL Ablation Study (`src/models/ablate_ttl.py`)

Using native C++ TreeSHAP attributions (`pred_contribs=True`), explainability analysis revealed that synthetic testbed TTL values (`MIN_TTL`, `MAX_TTL`, `DNS_TTL_ANSWER`) strongly influenced predictions—highlighting how XAI surfaces lab-topology artifacts that aggregate accuracy metrics miss. *(Note: SHAP measures model feature attribution, not causal root cause.)*

To quantify how much performance depended on TTL artifacts versus genuine behavioral flow features, the model was retrained from scratch with all 3 TTL columns removed (`39 -> 36` features):

| Metric | Full Model (39 Features, With TTL) | TTL-Ablated Model (36 Features, No TTL) | Delta |
| :--- | :---: | :---: | :---: |
| **PR-AUC** | 0.9708 | 0.9689 | `-0.0019` |
| **Attack Precision** | 0.8474 | 0.8422 | `-0.0052` |
| **Attack Recall** | 0.9988 | 0.9991 | `+0.0003` |
| **Attack F1-Score** | 0.9169 | 0.9139 | `-0.0030` |
| **False Positive Rate** | 0.93% | 0.97% | `+0.04%` |
| **Zero-Day Backdoor Recall** | 100.00% | 99.72% | `-0.28%` |

Removing TTL features causes only a `-0.0030` F1 shift, confirming that the classifier relies primarily on behavioral traffic signals (byte volumes, packet-size distributions, TCP flags, and directional throughput) rather than testbed TTL shortcuts.

---

### 3. Leave-One-Attack-Family-Out (LOAO) Zero-Day Benchmark (`src/models/eval_zeroday.py`)

To test cross-family generalization without cherry-picking a single held-out class, each of the **9 attack families** was held out 100% from training in turn (`Training Benign + remaining 8 families` used for training), and evaluated on both the unseen attack family and the held-out `Benign` test split (`164,246` flows) to verify that high zero-day recall does not come from elevated false positives:

| Held-Out Attack Family | Unseen Flows | Caught | Zero-Day Recall | Held-Out Benign FPR |
| :--- | :---: | :---: | :---: | :---: |
| **Backdoor** | 717 | 717 | **100.00%** | 0.95% |
| **Shellcode** | 1,427 | 1,427 | **100.00%** | 0.94% |
| **Worms** | 69 | 69 | **100.00%** | 0.94% |
| **Reconnaissance** | 1,143 | 1,142 | **99.91%** | 0.94% |
| **Generic** | 4,264 | 4,239 | **99.41%** | 0.94% |
| **Analysis** | 762 | 755 | **99.08%** | 0.94% |
| **DoS** | 3,848 | 3,808 | **98.96%** | 0.94% |
| **Exploits** | 23,733 | 20,582 | **86.72%** | 0.93% |
| **Fuzzers** | 7,405 | 1,579 | **21.32%** | 0.49% |
| **Macro Mean (Equal weight per family)** | — | — | **89.49%** | **0.89%** |
| **Pooled Micro Recall (Flow-weighted)** | **43,368** | **34,318** | **79.13%** | **0.89%** |

*Note on aggregation & fold sensitivity:* Because rare families like `Worms` (`69` flows) carry equal weight to high-volume families like `Exploits` (`23,733` flows) in the **89.49% macro mean**, flow-weighted **pooled recall is 79.13%** (`34,318 / 43,368`). Every held-out run maintains `<1%` Benign FPR (`0.49%–0.95%`). Zero-day folds train on the 80% benign split so held-out FPR is measured on unseen benign flows; this slightly changes `scale_pos_weight` per fold, and `Exploits`/`Fuzzers` recall is sensitive to it. Across 3 random seeds (`42, 123, 2024`; `reports/zeroday_stability.json`), unseen `Exploits` recall ranges from **85.83% to 86.72%** and `Fuzzers` recall ranges from **21.32% to 22.69%**, confirming that malformed application-layer probes overlap closely with benign edge-case sessions at the NetFlow metadata level when no fuzzing examples appear in training.

---

### 4. Threshold Sensitivity, Uncalibrated Scores & PR Curve (`reports/pr_curve.png`)

![Precision-Recall Curve](reports/pr_curve.png)

Because training uses `scale_pos_weight=19.25` to counter class imbalance, output scores are shifted upward and are **uncalibrated** (a score of `0.50` does *not* represent a 50% posterior probability of attack; post-hoc calibration such as Platt scaling or isotonic regression would be required if calibrated risk probabilities were needed).

Threshold selection was evaluated on a **strict 20% validation split carved out of `train.parquet`** (`random_state=42`), where the F1-maximizing threshold is **`0.9415`** (`Val F1 = 0.9416`). Evaluating operating points on `test_known.parquet` shows the trade-off between missed attacks (`FN`) and analyst alert noise (`FP`):

| Score Threshold | Precision | Recall | Attack F1 | FPR | False Alarms (`FP`) | Missed Attacks (`FN`) | Operating Profile |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`0.3000`** | 0.8433 | 0.9996 | 0.9148 | 0.97% | 1,585 | 3 | Maximum sensitivity (near-zero misses) |
| **`0.5000`** *(Default)* | 0.8474 | 0.9988 | 0.9169 | 0.93% | 1,534 | 10 | **High-recall SOC triage** (~1 in 6.5 alerts is FP) |
| **`0.7000`** | 0.8519 | 0.9962 | 0.9185 | 0.90% | 1,477 | 32 | Balanced high-recall operating point |
| **`0.8500`** | 0.8636 | 0.9889 | 0.9220 | 0.81% | 1,332 | 95 | Reduced alert volume |
| **`0.9415`** *(Val-Optimal F1)* | 0.9138 | 0.9525 | 0.9328 | 0.47% | 766 | 405 | Cuts false alarms by 50%, misses 405 attacks |

---

### 5. Multi-Class Diagnostic: Per-Family Precision & F1 (`reports/threshold_and_multiclass.json`)

To measure per-family Precision and F1 directly, a **10-class XGBoost diagnostic model** was trained with identical hyperparameters:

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

Fine-grained 10-class separation degrades on low-volume reconnaissance/analysis flows (`F1 = 0.025–0.188`) due to flow-metadata overlap with `Exploits` and benign edge cases—validating the design choice of **binary intrusion detection + TreeSHAP + MITRE ATT&CK rule mapping**.

---

## Limitations & Real-World Caveats

- **Leakage-Controlled vs. Strict Temporal Splits:** While exact duplicates (`1.12M+` rows) and IP/source-port identifiers were removed before splitting, stratified random splitting does not account for near-duplicate flow bursts or chronological ordering; temporal/host-grouped splitting is the next validation step for production deployment.
- **Uncalibrated Probabilities:** `scale_pos_weight=19.25` shifts raw predicted scores upward; post-hoc calibration (Platt/isotonic) is required before treating model outputs as calibrated probabilities.
- **Synthetic & Dated Benchmark Data:** UNSW-NB15 was generated in a 2015 IXIA PerfectStorm cyber-range testbed, which differs from modern enterprise TLS 1.3/QUIC traffic mixes.
- **Throughput Constraints:** Python-based Scapy `.pcap` parsing is intended for offline/triage captures; high-throughput line-rate deployment requires C/C++ flow exporters such as Zeek or Suricata.

---

## Quickstart

```bash
pip install -r requirements.txt
python src/data/prepare_data.py
python src/models/train_and_eval.py
python src/models/ablate_ttl.py
python src/models/eval_zeroday.py
python src/models/eval_zeroday_stability.py
python src/models/eval_thresholds_and_multiclass.py
pytest -v
streamlit run dashboard/app.py
uvicorn src.api.main:app --reload