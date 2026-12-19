
###  Assignment 4  ###

import argparse
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

EVENT_COLS = [f"E{i}" for i in range(1, 30)]
RANDOM_STATE = 42


def load_and_audit(data_dir: Path):
    events = pd.read_csv(data_dir / "Event_occurrence_matrix.csv")
    labels = pd.read_csv(data_dir / "anomaly_label.csv").rename(columns={"Label": "Label_actual"})

    missing_events = int(events[EVENT_COLS].isna().sum().sum())
    missing_type = int(events["Type"].isna().sum()) if "Type" in events.columns else 0
    dup_ids = int(events["BlockId"].duplicated().sum())
    dup_rows = int(events.duplicated().sum())
    neg_counts = int((events[EVENT_COLS] < 0).sum().sum())

    df = pd.merge(events, labels[["BlockId", "Label_actual"]], on="BlockId", how="inner", validate="one_to_one")
    mismatches = int((df["Label"].map({"Success": "Normal", "Fail": "Anomaly"}) != df["Label_actual"]).sum())
    assert mismatches == 0, f"Found {mismatches} label mismatches."
    assert missing_events == 0 and neg_counts == 0, "Invalid event values detected."

    audit = {
        "total_sessions": len(df),
        "normal": int((df["Label_actual"] == "Normal").sum()),
        "anomaly": int((df["Label_actual"] == "Anomaly").sum()),
        "missing_events": missing_events,
        "missing_type": missing_type,
        "dup_rows": dup_rows,
        "dup_block_ids": dup_ids,
        "negative_values": neg_counts,
        "label_mismatches": mismatches,
        "max_E3": int(df["E3"].max()),
        "max_E4": int(df["E4"].max()),
    }
    return df, audit


def build_features(df: pd.DataFrame, include_engineered: bool = True):
    # Whitelist E1-E29 only; exclude BlockId, Label, and Type to prevent leakage.
    X = df[EVENT_COLS].copy()
    if include_engineered:
        X["Total_Events"] = df[EVENT_COLS].sum(axis=1)
        X["Active_Event_Types"] = (df[EVENT_COLS] > 0).sum(axis=1)
        X["Maximum_Event_Count"] = df[EVENT_COLS].max(axis=1)
        X["Average_Event_Count"] = df[EVENT_COLS].mean(axis=1)
        X["Event_Count_Std"] = df[EVENT_COLS].std(axis=1)

    y = df["Label_actual"].map({"Normal": 0, "Anomaly": 1})
    if y.isna().any():
        raise ValueError("Invalid target label found.")
    assert np.isfinite(X.to_numpy(dtype=float)).all() and (X >= 0).all().all()
    return X, y.astype(int)


def split_data(X: pd.DataFrame, y: pd.Series, seed: int = RANDOM_STATE):
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, random_state=seed, stratify=y)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=seed, stratify=y_tmp)
    assert not (set(X_tr.index) & set(X_va.index))
    assert not (set(X_tr.index) & set(X_te.index))
    assert not (set(X_va.index) & set(X_te.index))
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def anomaly_probs(model, X: pd.DataFrame) -> np.ndarray:
    classes = list(model.classes_)
    return model.predict_proba(X)[:, classes.index(1)] if 1 in classes else np.zeros(len(X))


def best_f1_threshold(y_true, probs):
    prec, rec, thr = precision_recall_curve(y_true, probs)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    idx = int(np.argmax(f1))
    return float(thr[idx]), float(f1[idx]), float(average_precision_score(y_true, probs))


def make_lr(c_val: float, seed: int = RANDOM_STATE):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000, random_state=seed)),
    ])


def make_rf(depth, seed: int = RANDOM_STATE):
    return RandomForestClassifier(
        n_estimators=100, max_depth=depth, min_samples_leaf=2,
        class_weight="balanced_subsample", random_state=seed, n_jobs=-1,
    )


def train_and_select(X_tr, y_tr, X_va, y_va, seed: int = RANDOM_STATE):
    t0 = time.perf_counter()
    base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    base_time = time.perf_counter() - t0

    lr_runs = []
    for c_val in (0.1, 1.0, 10.0):
        m = make_lr(c_val, seed)
        t0 = time.perf_counter()
        m.fit(X_tr, y_tr)
        dt = time.perf_counter() - t0
        thr, f1, ap = best_f1_threshold(y_va, anomaly_probs(m, X_va))
        print(f"LR C={c_val:<4} | val_f1={f1:.5f} | pr_auc={ap:.5f} | thr={thr:.4f} | {dt:.2f}s")
        lr_runs.append((f1, ap, f"C={c_val}", m, thr, dt))
    best_lr = max(lr_runs, key=lambda r: (r[0], r[1]))

    rf_runs = []
    for depth in (15, None):
        m = make_rf(depth, seed)
        t0 = time.perf_counter()
        m.fit(X_tr, y_tr)
        dt = time.perf_counter() - t0
        thr, f1, ap = best_f1_threshold(y_va, anomaly_probs(m, X_va))
        print(f"RF depth={str(depth):<4} | val_f1={f1:.5f} | pr_auc={ap:.5f} | thr={thr:.4f} | {dt:.2f}s")
        rf_runs.append((f1, ap, f"trees=100, depth={depth}", m, thr, dt))
    best_rf = max(rf_runs, key=lambda r: (r[0], r[1]))

    return {
        "Majority Class Baseline": (base, 0.5, base_time, "most_frequent"),
        "Logistic Regression": (best_lr[3], best_lr[4], best_lr[5], best_lr[2]),
        "Random Forest": (best_rf[3], best_rf[4], best_rf[5], best_rf[2]),
    }


def evaluate_models(selected: dict, X_te, y_te):
    rows, preds, probs = [], {}, {}
    for name, (model, thr, train_s, cfg) in selected.items():
        t0 = time.perf_counter()
        p = anomaly_probs(model, X_te)
        y_hat = (p >= thr).astype(int)
        inf_s = time.perf_counter() - t0
        tn, fp, fn, tp = confusion_matrix(y_te, y_hat, labels=[0, 1]).ravel()
        rows.append({
            "Model": name, "Config": cfg,
            "Accuracy": accuracy_score(y_te, y_hat),
            "Precision": precision_score(y_te, y_hat, zero_division=0),
            "Recall": recall_score(y_te, y_hat, zero_division=0),
            "F1-Score": f1_score(y_te, y_hat, zero_division=0),
            "PR-AUC": average_precision_score(y_te, p),
            "FPR": fp / (fp + tn) if (fp + tn) else 0.0,
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
            "Train Time (s)": train_s, "Inference Time (s)": inf_s,
            "Inference (ms/session)": inf_s / len(X_te) * 1000,
            "Threshold": thr,
        })
        preds[name], probs[name] = y_hat, p
    return pd.DataFrame(rows), preds, probs


def run_ablation(df: pd.DataFrame, seed: int = RANDOM_STATE):
    rows = []
    for use_eng, tag in ((False, "Raw E1-E29 (29)"), (True, "Raw + Engineered (34)")):
        X, y = build_features(df, include_engineered=use_eng)
        X_tr, X_va, _, y_tr, y_va, _ = split_data(X, y, seed)
        for name, model in (("Logistic Regression (C=10)", make_lr(10.0, seed)), ("Random Forest (depth=15)", make_rf(15, seed))):
            model.fit(X_tr, y_tr)
            thr, f1, ap = best_f1_threshold(y_va, anomaly_probs(model, X_va))
            rows.append({"Feature Set": tag, "Model": name, "Val F1": f1, "Val PR-AUC": ap, "Threshold": thr})
    return pd.DataFrame(rows)


def save_plots(out_dir: Path, y_te, preds: dict, probs: dict, fi_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, y_hat) in zip(axes, preds.items()):
        cm = confusion_matrix(y_te, y_hat, labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Normal", "Anomaly"], yticklabels=["Normal", "Anomaly"], ax=ax)
        ax.set(title=name, xlabel="Predicted", ylabel="Actual")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    plt.figure(figsize=(7, 5))
    for name in ("Logistic Regression", "Random Forest"):
        prec, rec, _ = precision_recall_curve(y_te, probs[name])
        plt.plot(rec, prec, label=f"{name} (AP={average_precision_score(y_te, probs[name]):.4f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall Curve (Test Set)")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(out_dir / "precision_recall_curve.png", dpi=150)
    plt.close()

    top = fi_df.head(15).sort_values("Importance")
    plt.figure(figsize=(8, 5))
    plt.barh(top["Feature"], top["Importance"])
    plt.xlabel("Importance"); plt.title("Top 15 Random Forest Features"); plt.tight_layout()
    plt.savefig(out_dir / "feature_importance.png", dpi=150)
    plt.close()


def save_errors(out_dir: Path, X_te: pd.DataFrame, y_te: pd.Series, preds: dict):
    summary, samples = [], []
    for name, y_hat in preds.items():
        err = X_te.assign(Model=name, Actual=y_te.to_numpy(), Predicted=y_hat)
        err["Error_Type"] = np.select(
            [(err["Actual"] == 0) & (err["Predicted"] == 1), (err["Actual"] == 1) & (err["Predicted"] == 0)],
            ["False Positive", "False Negative"], default="Correct",
        )
        fp, fn = err[err["Error_Type"] == "False Positive"], err[err["Error_Type"] == "False Negative"]
        summary.append({"Model": name, "False Positives": len(fp), "False Negatives": len(fn)})
        samples.extend([fp.head(5), fn.head(5)])
    pd.DataFrame(summary).to_csv(out_dir / "error_summary.csv", index=False)
    if samples:
        pd.concat(samples).to_csv(out_dir / "error_samples.csv", index_label="RowIndex")


def main():
    p = argparse.ArgumentParser(description="Group 11 HDFS_v1 anomaly detection pipeline.")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--no-save-models", action="store_true")
    p.add_argument("--skip-ablation", action="store_true")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df, audit = load_and_audit(args.data_dir)
    print("Audit:", audit)

    X, y = build_features(df, include_engineered=True)
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_data(X, y)
    print(f"Splits | train={len(X_tr)} val={len(X_va)} test={len(X_te)} | features={X.shape[1]}")

    selected = train_and_select(X_tr, y_tr, X_va, y_va)
    comp, preds, probs = evaluate_models(selected, X_te, y_te)
    comp.to_csv(args.out_dir / "model_comparison.csv", index=False)
    print("\nTest Set Results:\n" + comp.round(4).to_string(index=False))

    rf = selected["Random Forest"][0]
    fi = pd.DataFrame({"Feature": X.columns, "Importance": rf.feature_importances_}).sort_values("Importance", ascending=False)
    fi.to_csv(args.out_dir / "feature_importance.csv", index=False)

    save_errors(args.out_dir, X_te, y_te, preds)
    save_plots(args.out_dir, y_te, preds, probs, fi)

    if not args.skip_ablation:
        abl = run_ablation(df)
        abl.to_csv(args.out_dir / "ablation_raw_vs_engineered.csv", index=False)
        print("\nValidation Ablation:\n" + abl.round(5).to_string(index=False))

    if not args.no_save_models:
        mdir = args.out_dir / "models"
        mdir.mkdir(exist_ok=True)
        joblib.dump(selected["Majority Class Baseline"][0], mdir / "baseline.pkl")
        joblib.dump(selected["Logistic Regression"][0], mdir / "logistic_regression.pkl")
        joblib.dump(rf, mdir / "random_forest.pkl")
        joblib.dump({k: v[1] for k, v in selected.items()}, mdir / "thresholds.pkl")

    print(f"\nSaved outputs to {args.out_dir}/")


if __name__ == "__main__":
    main()
