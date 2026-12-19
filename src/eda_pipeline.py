
###  Assignment 3  ###

import os
import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def inspect_npz_files(data_dir=DATA_DIR):
    x_path = os.path.join(data_dir, "x_data.npy")
    y_path = os.path.join(data_dir, "y_data.npy")
    if os.path.exists(x_path) and os.path.exists(y_path):
        x_data = np.load(x_path, allow_pickle=True)
        y_data = np.load(y_path, allow_pickle=True)
        print(f"[NPZ Loaded] x_data shape: {x_data.shape}, dtype: {x_data.dtype}")
        print(f"[NPZ Loaded] y_data shape: {y_data.shape}, positive anomalies: {int(np.sum(y_data))}")
    else:
        print("[Info] x_data.npy / y_data.npy not found in data/ — skipping NPZ check.")


def run_quality_audit(df_labels, df_matrix, df_traces):
    print("=" * 60)
    print("TASK 4: SYSTEMATIC DATA QUALITY AUDIT")
    print("=" * 60)
    print(f"anomaly_label.csv rows:           {len(df_labels):,}")
    print(f"Event_occurrence_matrix.csv rows: {len(df_matrix):,}")
    print(f"Event_traces.csv rows:            {len(df_traces):,}")

    # 1. Missing values
    print("\n[1] Missing Values per Column (Event_occurrence_matrix):")
    print(df_matrix.isna().sum()[df_matrix.isna().sum() > 0])

    # 2. Duplicate BlockIds
    print(f"\n[2] Duplicate BlockIds in anomaly_label: {df_labels['BlockId'].duplicated().sum()}")
    print(f"    Duplicate BlockIds in matrix:        {df_matrix['BlockId'].duplicated().sum()}")

    # 3. Class Imbalance
    vc = df_labels["Label"].value_counts()
    pct = df_labels["Label"].value_counts(normalize=True) * 100
    print("\n[3] Target Class Distribution:")
    for lbl in vc.index:
        print(f"    {lbl:<10}: {vc[lbl]:>8,} ({pct[lbl]:.2f}%)")

    # 4. Label consistency check between anomaly_label.csv and Event_occurrence_matrix.csv
    merged = pd.merge(df_labels, df_matrix[["BlockId", "Label", "Type"]], on="BlockId", suffixes=("_target", "_matrix"))
    expected_map = merged["Label_target"].map({"Normal": "Success", "Anomaly": "Fail"})
    mismatches = (expected_map != merged["Label_matrix"]).sum()
    print(f"\n[4] Cross-file Label Mismatches (Normal<->Success, Anomaly<->Fail): {mismatches}")


def main():
    tpl_path = os.path.join(DATA_DIR, "HDFS.log_templates.csv")
    templates = pd.read_csv(tpl_path)
    print(f"Loaded {len(templates)} log event templates (E1..E{len(templates)}).")

    inspect_npz_files(DATA_DIR)

    lbl_path = os.path.join(DATA_DIR, "anomaly_label.csv")
    mat_path = os.path.join(DATA_DIR, "Event_occurrence_matrix.csv")
    trc_path = os.path.join(DATA_DIR, "Event_traces.csv")

    if os.path.exists(lbl_path) and os.path.exists(mat_path) and os.path.exists(trc_path):
        df_labels = pd.read_csv(lbl_path)
        df_matrix = pd.read_csv(mat_path)
        df_traces = pd.read_csv(trc_path)
        run_quality_audit(df_labels, df_matrix, df_traces)
    else:
        print("\n[Notice] Full multi-MB CSVs not present in data/. Place anomaly_label.csv, "
              "Event_occurrence_matrix.csv, and Event_traces.csv in data/ to run full dataset audit.")


if __name__ == "__main__":
    main()
