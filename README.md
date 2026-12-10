# XAI-NIDS: Explainable AI Network Intrusion Detection System

An end-to-end, leakage-free **Network Intrusion Detection System (NIDS)** combining **XGBoost** classification, **TreeSHAP** explainability, **MITRE ATT&CK** threat mapping, **Kolmogorov-Smirnov drift detection**, a **FastAPI** inference microservice, and a **Streamlit SOC Analyst Console**.

---

## Reproducibility & Experimental Setup

* **Dataset:** [NF-UNSW-NB15-v2](https://staff.itee.uq.edu.au/marius/NIDS_datasets/) (`NF-UNSW-NB15-V2.parquet`, NetFlow v9 feature set derived from the UNSW-NB15 cyber-range dataset).
* **Leakage Prevention & Preprocessing (`src/data/prepare_data.py`):**
  * Dropped topology identifiers (`IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_SRC_PORT`) and `DNS_QUERY_ID`.
  * Removed `NaN`/`Inf` rows and deduplicated **1.12M+ exact duplicate rows** prior to splitting so identical flows never appear across train and test sets.
* **Train / Test Split:** Stratified **80% / 20%** split (`random_state=42`) on known traffic (`691,104` training flows; `172,776` known test flows), with `Backdoor` (`717` flows) held out for primary zero-day testing (`19.25:1` benign-to-attack ratio in training).
* **Model & Hyperparameters (`src/models/train_and_eval.py`):**
  * `XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=19.25, tree_method="hist", random_state=42)`
  * Classification decision threshold: `0.50` on predicted intrusion probability (`predict_proba`).

---

## Benchmark Results

### 1. Known Traffic Evaluation & Confusion Matrix (`reports/eval_metrics.json`)

| Evaluation Metric | Result | Notes |
| :--- | :---: | :--- |
| **PR-AUC** | **0.9708** | Precision-recall area under 19.25:1 class imbalance |
| **Attack Precision** | **0.8474** | `8,520` true attacks out of `10,054` total alerts |
| **Attack Recall** | **0.9988** | `8,520` caught out of `8,530` actual attack flows |
| **Attack F1-Score** | **0.9169** | Harmonic mean of attack precision and recall |
| **False Positive Rate (FPR)** | **0.9340%** | `1,534` false alarms across `164,246` benign flows |

**Confusion Matrix (`172,776` known test flows):**

| | Predicted Benign (`0`) | Predicted Attack (`1`) |
| :--- | :---: | :---: |
| **Actual Benign (`0`)** | **162,712** (TN) | **1,534** (FP) |
| **Actual Attack (`1`)** | **10** (FN) | **8,520** (TP) |

**Per-Attack-Family Detection Breakdown (Known Test Split):**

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

Evaluating zero-day generalization on a single held-out class (`Backdoor`, `717/717`) can overstate robustness if that class shares strong structural signatures with other training attacks. To test true cross-family generalization, each of the **9 attack families** was held out 100% from training in turn (`Benign + remaining 8 families` used for training):

| Held-Out Attack Family | Unseen Flows | Caught | Zero-Day Recall |
| :--- | :---: | :---: | :---: |
| **Backdoor** | 717 | 717 | **100.00%** |
| **Worms** | 69 | 69 | **100.00%** |
| **Shellcode** | 1,427 | 1,426 | **99.93%** |
| **Reconnaissance** | 1,143 | 1,142 | **99.91%** |
| **Generic** | 4,264 | 4,239 | **99.41%** |
| **DoS** | 3,848 | 3,809 | **98.99%** |
| **Analysis** | 762 | 750 | **98.43%** |
| **Exploits** | 23,733 | 20,308 | **85.57%** |
| **Fuzzers** | 7,405 | 1,657 | **22.38%** |
| **Macro Mean (All 9 Families)** | — | — | **89.40%** |

While volumetric, reconnaissance, and shellcode-based attacks transfer strongly (`98.4%–100%`), unseen **Fuzzers** (`22.38%`) and **Exploits** (`85.57%`) exhibit lower zero-day recall because malformed application-layer probes closely resemble benign edge-case sessions at the NetFlow metadata level when no fuzzing examples are present in training.

---

## Limitations & Real-World Caveats

* **Synthetic & Dated Benchmark Data:** UNSW-NB15 was generated in a 2015 IXIA PerfectStorm cyber-range testbed. Modern enterprise and cloud networks feature different application mixes, encryption ratios (TLS 1.3/QUIC), and background noise.
* **Threshold & Class-Balance Calibration:** The `0.50` decision threshold was evaluated under this dataset's `19.25:1` benign-to-attack ratio. Even a `0.93%` FPR produces thousands of daily alerts on high-volume links, requiring site-specific threshold tuning and alert triage in production.
* **Domain Shift & Throughput Constraints:** Models trained on offline NetFlow records require continuous drift monitoring (via the built-in KS drift detector) and periodic retraining on local traffic. Additionally, Python-based Scapy `.pcap` parsing is intended for offline/triage captures; high-throughput line-rate deployment requires C/C++ flow exporters such as Zeek or Suricata.

---

## Quickstart

```bash
pip install -r requirements.txt
python src/data/prepare_data.py
python src/models/train_and_eval.py
python src/models/ablate_ttl.py
python src/models/eval_zeroday.py
pytest -v
streamlit run dashboard/app.py
uvicorn src.api.main:app --reload