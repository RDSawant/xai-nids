from collections import defaultdict
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from scapy.all import IP, TCP, UDP, rdpcap, wrpcap

def create_sample_pcap(pcap_path: Path) -> None:
    """Generate a synthetic .pcap file with 1 normal HTTPS flow and 1 malicious C2/exploit flow."""
    pcap_path.parent.mkdir(parents=True, exist_ok=True)
    packets = []

    # Flow 1: Normal HTTPS session (TTL=64/56, standard port 443)
    t = 1700000000.0
    p1 = IP(src="192.168.1.10", dst="93.184.216.34", ttl=64) / TCP(sport=51234, dport=443, flags="S", window=64240)
    p1.time = t
    p2 = IP(src="93.184.216.34", dst="192.168.1.10", ttl=56) / TCP(sport=443, dport=51234, flags="SA", window=65535)
    p2.time = t + 0.02
    p3 = IP(src="192.168.1.10", dst="93.184.216.34", ttl=64) / TCP(sport=51234, dport=443, flags="PA", window=64240) / (b"A" * 512)
    p3.time = t + 0.05
    p4 = IP(src="93.184.216.34", dst="192.168.1.10", ttl=56) / TCP(sport=443, dport=51234, flags="PA", window=65535) / (b"B" * 1200)
    p4.time = t + 0.09
    packets.extend([p1, p2, p3, p4])

    # Flow 2: Malicious Backdoor / Exploit session (TTL=254, port 4444, crafted flags & payload)
    t2 = 1700000005.0
    a1 = IP(src="10.0.0.99", dst="192.168.1.50", ttl=254) / TCP(sport=40111, dport=4444, flags="S", window=1024)
    a1.time = t2
    a2 = IP(src="192.168.1.50", dst="10.0.0.99", ttl=62) / TCP(sport=4444, dport=40111, flags="SA", window=5840)
    a2.time = t2 + 0.002
    a3 = IP(src="10.0.0.99", dst="192.168.1.50", ttl=254) / TCP(sport=40111, dport=4444, flags="PA", window=1024) / (b"X" * 980)
    a3.time = t2 + 0.005
    a4 = IP(src="192.168.1.50", dst="10.0.0.99", ttl=62) / TCP(sport=4444, dport=40111, flags="FA", window=5840) / (b"Y" * 240)
    a4.time = t2 + 0.010
    packets.extend([a1, a2, a3, a4])

    wrpcap(str(pcap_path), packets)

def pcap_to_netflows(pcap_path: Path, feature_cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Aggregate raw packets from a .pcap file into bidirectional NetFlow feature rows."""
    packets = rdpcap(str(pcap_path))
    flows = defaultdict(list)

    for pkt in packets:
        if IP not in pkt:
            continue
        ip = pkt[IP]
        proto = int(ip.proto)
        sport = int(pkt[TCP].sport) if TCP in pkt else (int(pkt[UDP].sport) if UDP in pkt else 0)
        dport = int(pkt[TCP].dport) if TCP in pkt else (int(pkt[UDP].dport) if UDP in pkt else 0)

        endpoints = tuple(sorted([(ip.src, sport), (ip.dst, dport)]))
        flows[(endpoints, proto)].append((float(pkt.time), ip.src, sport, ip.dst, dport, len(ip), int(ip.ttl), pkt))

    rows, summaries = [], []

    for (_, proto), pkts in flows.items():
        pkts.sort(key=lambda x: x[0])
        client_ip, client_port = pkts[0][1], pkts[0][2]
        server_ip, server_port = pkts[0][3], pkts[0][4]

        in_bytes = out_bytes = in_pkts = out_pkts = 0
        client_flags = server_flags = win_in = win_out = 0
        ttls, sizes, times = [], [], []
        b_128 = b_256 = b_512 = b_1024 = b_1514 = 0

        for ts, src, sp, dst, dp, size, ttl, raw_pkt in pkts:
            times.append(ts)
            ttls.append(ttl)
            sizes.append(size)

            if size <= 128:
                b_128 += 1
            elif size <= 256:
                b_256 += 1
            elif size <= 512:
                b_512 += 1
            elif size <= 1024:
                b_1024 += 1
            else:
                b_1514 += 1

            flags = int(raw_pkt[TCP].flags) if TCP in raw_pkt else 0
            win = int(raw_pkt[TCP].window) if TCP in raw_pkt else 0

            if src == client_ip and sp == client_port:
                in_bytes += size
                in_pkts += 1
                client_flags |= flags
                win_in = max(win_in, win)
            else:
                out_bytes += size
                out_pkts += 1
                server_flags |= flags
                win_out = max(win_out, win)

        dur_sec = max(times[-1] - times[0], 1e-6)
        dur_ms = int((times[-1] - times[0]) * 1000)

        extracted = {
            "L4_DST_PORT": server_port,
            "PROTOCOL": proto,
            "IN_BYTES": in_bytes,
            "IN_PKTS": in_pkts,
            "OUT_BYTES": out_bytes,
            "OUT_PKTS": out_pkts,
            "TCP_FLAGS": client_flags | server_flags,
            "CLIENT_TCP_FLAGS": client_flags,
            "SERVER_TCP_FLAGS": server_flags,
            "FLOW_DURATION_MILLISECONDS": dur_ms,
            "DURATION_IN": dur_ms,
            "DURATION_OUT": dur_ms,
            "MIN_TTL": min(ttls),
            "MAX_TTL": max(ttls),
            "LONGEST_FLOW_PKT": max(sizes),
            "SHORTEST_FLOW_PKT": min(sizes),
            "MIN_IP_PKT_LEN": min(sizes),
            "MAX_IP_PKT_LEN": max(sizes),
            "SRC_TO_DST_SECOND_BYTES": int(in_bytes / max(dur_sec, 1.0)),
            "DST_TO_SRC_SECOND_BYTES": int(out_bytes / max(dur_sec, 1.0)),
            "SRC_TO_DST_AVG_THROUGHPUT": int((in_bytes * 8) / dur_sec),
            "DST_TO_SRC_AVG_THROUGHPUT": int((out_bytes * 8) / dur_sec),
            "NUM_PKTS_UP_TO_128_BYTES": b_128,
            "NUM_PKTS_128_TO_256_BYTES": b_256,
            "NUM_PKTS_256_TO_512_BYTES": b_512,
            "NUM_PKTS_512_TO_1024_BYTES": b_1024,
            "NUM_PKTS_1024_TO_1514_BYTES": b_1514,
            "TCP_WIN_MAX_IN": win_in,
            "TCP_WIN_MAX_OUT": win_out,
        }

        rows.append({col: float(extracted.get(col, 0.0)) for col in feature_cols})
        summaries.append(f"{client_ip}:{client_port} -> {server_ip}:{server_port} (Proto {proto}, {in_pkts + out_pkts} pkts)")

    return pd.DataFrame(rows), summaries

if __name__ == "__main__":
    sample_pcap = Path("data/samples/sample_capture.pcap")
    create_sample_pcap(sample_pcap)

    artifact = joblib.load("models/xgb_nids.joblib")
    model = artifact["model"]
    feature_cols = artifact["features"]

    X_flows, flow_labels = pcap_to_netflows(sample_pcap, feature_cols)
    probs = model.predict_proba(X_flows)[:, 1] * 100
    shap_vals = model.get_booster().predict(xgb.DMatrix(X_flows), pred_contribs=True)[:, :-1]

    print(f"=== XAI-NIDS PCAP SCANNER: {sample_pcap} ===\n")
    for i, label in enumerate(flow_labels):
        verdict = "MALICIOUS" if probs[i] >= 50.0 else "BENIGN"
        top_idx = np.argsort(shap_vals[i])[::-1][:3]
        drivers = [f"{feature_cols[j]}={X_flows.iloc[i][feature_cols[j]]:g} (+{shap_vals[i][j]:.2f})" for j in top_idx if shap_vals[i][j] > 0]
        print(f"Flow #{i+1}: {label}")
        print(f"  Verdict    : {verdict} ({probs[i]:.2f}% risk)")
        print(f"  Top Drivers: {', '.join(drivers) if drivers else 'Normal baseline behavior'}")
        print("-" * 65)
