# XAI-NIDS: Explainable AI Network Intrusion Detection System

An end-to-end, leakage-free **Network Intrusion Detection System (NIDS)** combining **XGBoost** classification, **TreeSHAP** explainability, **MITRE ATT&CK** threat mapping, **Kolmogorov-Smirnov drift detection**, a **FastAPI** inference microservice, and a **Streamlit SOC Analyst Console**.

## Benchmark Results (NF-UNSW-NB15-v2)

Evaluated after removing topology identifiers (IPV4_SRC_ADDR, IPV4_DST_ADDR, L4_SRC_PORT) and deduplicating **1.12M+ exact duplicate rows** to prevent train-test leakage:

| Evaluation Metric | Result | Engineering Significance |
| :--- | :--- | :--- |
| **PR-AUC (Known Traffic)** | **0.9708** | High precision-recall separation under 19.25:1 class imbalance |
| **Attack F1-Score** | **0.9169** | Strong balance between threat catch rate and alert fatigue |
| **False Positive Rate (FPR)** | **0.9340%** | Only 1,534 false alarms across 164,246 benign flows |
| **Zero-Day Recall (Backdoor)** | **100.00% (717/717)** | Held out 100% of Backdoor flows during training to verify unseen threat generalization |

### Key XAI Finding: Exposing Dataset Shortcuts
Using native C++ TreeSHAP attributions (pred_contribs=True), explainability analysis revealed that synthetic testbed TTL values (MIN_TTL = 62 or 254) heavily influenced predictions—demonstrating how XAI uncovers lab-environment artifacts that black-box accuracy metrics miss. *(Note: SHAP explains model feature attribution rather than causal root-cause.)*

## Quickstart

    pip install -r requirements.txt
    python src/data/prepare_data.py
    python src/models/train_and_eval.py
    pytest -v
    streamlit run dashboard/app.py
    uvicorn src.api.main:app --reload

## Raw Packet Capture (.pcap) Ingestion

    python src/ingestion/pcap_parser.py

