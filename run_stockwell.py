#!/usr/bin/env python3
"""Run the Stockwell Transform arrhythmia pipeline directly (no notebook)."""

import os, json, time, warnings
import numpy as np
import wfdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

from scipy.signal import find_peaks, butter, filtfilt
from scipy.fft import fft, ifft, fftfreq
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    precision_score,
    recall_score,
    f1_score,
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "test_arrhythmia", "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Output directory: {OUTPUT_DIR}")

# ── CONFIG ───────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "ecg-arrhythmia-data")
SAMPLING_RATE = 500
LEAD_INDEX = 1  # Lead II
WINDOW = 125  # ±125 samples = ±250ms at 500 Hz
MIN_SAMPLES_PER_CLASS = 30

print(f"Data directory: {DATA_DIR}")
print(f"Beat window: ±{WINDOW} samples = ±{WINDOW / SAMPLING_RATE * 1000:.0f}ms")

# ── 1. LOAD RECORDS ─────────────────────────────────────────────
metadata_path = os.path.join(DATA_DIR, "metadata.json")
with open(metadata_path) as f:
    metadata = json.load(f)

print(f"\nRecords in metadata: {len(metadata)}")

loaded_records = []
t0 = time.time()
for i, entry in enumerate(metadata):
    local_path = os.path.join(DATA_DIR, entry["subdir"], entry["name"])
    try:
        rec = wfdb.rdrecord(local_path)
        loaded_records.append(
            {
                "rec": rec,
                "class": entry["class"],
                "dx": entry.get("dx", ""),
                "name": entry["name"],
            }
        )
    except Exception:
        pass

print(f"\nLoaded {len(loaded_records)} records in {time.time() - t0:.2f}s")

class_counts = {}
for r in loaded_records:
    c = r["class"]
    class_counts[c] = class_counts.get(c, 0) + 1
print("\nClass distribution (records):")
for c in sorted(class_counts, key=class_counts.get, reverse=True):
    print(f"  {c:>5s}: {class_counts[c]:4d} records")


# ── 2. PREPROCESSING + BEAT SEGMENTATION ───────────────────────
def bandpass_filter(sig, fs, low=0.5, high=40.0):
    nyq = fs / 2
    b, a = butter(4, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, sig)


def detect_r_peaks(ecg, fs):
    diff_ecg = np.diff(ecg)
    squared = diff_ecg**2
    win_size = int(0.15 * fs)
    integrated = np.convolve(squared, np.ones(win_size) / win_size, mode="same")
    r_peaks, _ = find_peaks(
        integrated, distance=int(0.25 * fs), height=np.percentile(integrated, 60)
    )
    return r_peaks


print("\nSegmenting beats...")
all_beats = []
all_labels = []

for ri, entry in enumerate(loaded_records):
    rec = entry["rec"]
    cls = entry["class"]
    sig = rec.p_signal[:, LEAD_INDEX]
    fs = rec.fs

    sig_filt = bandpass_filter(sig, fs)
    sig_norm = (sig_filt - sig_filt.mean()) / (sig_filt.std() + 1e-8)
    r_peaks = detect_r_peaks(sig_norm, fs)

    for rp in r_peaks:
        s, e = rp - WINDOW, rp + WINDOW
        if s >= 0 and e <= len(sig_norm):
            all_beats.append(sig_norm[s:e])
            all_labels.append(cls)

    if (ri + 1) % 50 == 0:
        print(
            f"  Processed {ri + 1}/{len(loaded_records)} records, {len(all_beats)} beats"
        )

all_beats = np.array(all_beats)
all_labels = np.array(all_labels)

print(f"\nTotal beats: {len(all_beats)}  |  Beat length: {all_beats.shape[1]} samples")
label_counts = {}
for l in all_labels:
    label_counts[l] = label_counts.get(l, 0) + 1
print("Beat class distribution:")
for c in sorted(label_counts, key=label_counts.get, reverse=True):
    print(
        f"  {c:>5s}: {label_counts[c]:6d} beats ({label_counts[c] / len(all_labels) * 100:.1f}%)"
    )

valid_classes = [c for c, cnt in label_counts.items() if cnt >= MIN_SAMPLES_PER_CLASS]
mask = np.array([l in valid_classes for l in all_labels])
all_beats = all_beats[mask]
all_labels = all_labels[mask]

print(f"\nAfter filtering (min {MIN_SAMPLES_PER_CLASS} beats/class):")
print(
    f"  {len(all_beats)} beats across {len(set(all_labels))} classes: {sorted(set(all_labels))}"
)


# ── 3. STOCKWELL TRANSFORM ─────────────────────────────────────
def stockwell_transform(x):
    N = len(x)
    X = fft(x)
    f = fftfreq(N)
    S = np.zeros((N, N), dtype=complex)
    for n in range(1, N):
        gaussian = np.exp(-2 * np.pi**2 * f**2 / (f[n] ** 2 + 1e-10))
        S[n] = ifft(np.roll(X, -n) * gaussian)
    S[0] = np.mean(x)
    return np.abs(S)


def extract_st_features(st_matrix):
    n_freq = st_matrix.shape[0]
    feats = [st_matrix.mean(), st_matrix.std(), st_matrix.max(), st_matrix.min()]
    for band in np.array_split(st_matrix, 8, axis=0):
        feats += [band.mean(), band.std(), band.max()]
    for win in np.array_split(st_matrix, 8, axis=1):
        feats += [win.mean(), win.std(), win.max()]
    low = st_matrix[: n_freq // 4, :].sum()
    high = st_matrix[n_freq // 4 :, :].sum()
    feats.append(low / (high + 1e-10))
    psd = st_matrix.sum(axis=1)
    psd_norm = psd / (psd.sum() + 1e-10)
    psd_norm = psd_norm[psd_norm > 0]
    feats.append(-np.sum(psd_norm * np.log2(psd_norm + 1e-10)))
    t_energy = st_matrix.sum(axis=0)
    t_norm = t_energy / (t_energy.sum() + 1e-10)
    t_norm = t_norm[t_norm > 0]
    feats.append(-np.sum(t_norm * np.log2(t_norm + 1e-10)))
    return np.array(feats)


print(f"\nExtracting Stockwell Transform from {len(all_beats)} beats...")
X_feats = []
t0 = time.time()
for i, beat in enumerate(all_beats):
    st_mat = stockwell_transform(beat)
    X_feats.append(extract_st_features(st_mat))
    if (i + 1) % 100 == 0:
        elapsed = time.time() - t0
        rate = (i + 1) / elapsed
        eta = (len(all_beats) - i - 1) / rate
        print(f"  [{i + 1}/{len(all_beats)}] {rate:.1f} beats/s, ETA {eta:.0f}s")

X = np.array(X_feats)
print(f"\nFeature matrix: {X.shape}  ({X.shape[1]} features per beat)")
print(f"Total time: {time.time() - t0:.1f}s")

feat_names = (
    ["global_mean", "global_std", "global_max", "global_min"]
    + [f"band{i}_{s}" for i in range(8) for s in ("mean", "std", "max")]
    + [f"win{i}_{s}" for i in range(8) for s in ("mean", "std", "max")]
    + ["energy_ratio", "spectral_entropy", "temporal_entropy"]
)[: X.shape[1]]

# ── 4. ENCODE + SCALE + SPLIT ─────────────────────────────────
le = LabelEncoder()
y = le.fit_transform(all_labels)
n_classes = len(le.classes_)
class_names = list(le.classes_)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"\nClasses ({n_classes}): {class_names}")
print("Label distribution:")
for i, cn in enumerate(class_names):
    cnt = (y == i).sum()
    print(f"  {cn:>5s}: {cnt:6d} beats ({cnt / len(y) * 100:.1f}%)")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain: {len(X_train)} beats  |  Test: {len(X_test)} beats")

# ── 5. TRAIN XGBoost WITH SMOTE + CV ──────────────────────────
print("\nTraining XGBoost with SMOTE (train folds only)...")

xgb_params = dict(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="multi:softprob",
    num_class=n_classes,
    eval_metric="mlogloss",
    random_state=42,
    n_jobs=-1,
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_acc, cv_f1 = [], []

print(f"\n{'Fold':>4}  {'Acc':>7}  {'Macro-F1':>9}  {'Weighted-F1':>12}")
print("-" * 42)

for fold, (tr_idx, val_idx) in enumerate(cv.split(X_train, y_train), 1):
    X_tr, X_val = X_train[tr_idx], X_train[val_idx]
    y_tr, y_val = y_train[tr_idx], y_train[val_idx]

    class_counts_tr = np.bincount(y_tr, minlength=n_classes)
    min_count = class_counts_tr[class_counts_tr > 0].min()
    k_nbrs = max(1, min(5, min_count - 1))
    if min_count > 1:
        smote = SMOTE(k_neighbors=k_nbrs, random_state=42)
        X_tr_res, y_tr_res = smote.fit_resample(X_tr, y_tr)
    else:
        X_tr_res, y_tr_res = X_tr, y_tr

    clf = XGBClassifier(**xgb_params)
    clf.fit(X_tr_res, y_tr_res)
    y_val_pred = clf.predict(X_val)

    acc = accuracy_score(y_val, y_val_pred)
    mf1 = f1_score(y_val, y_val_pred, average="macro", zero_division=0)
    wf1 = f1_score(y_val, y_val_pred, average="weighted", zero_division=0)

    cv_acc.append(acc)
    cv_f1.append(mf1)
    print(f"  {fold:>2}   {acc * 100:>6.2f}%  {mf1 * 100:>8.2f}%  {wf1 * 100:>10.2f}%")

cv_acc = np.array(cv_acc)
cv_f1 = np.array(cv_f1)

print("-" * 42)
print(f"Mean   {cv_acc.mean() * 100:>6.2f}%  {cv_f1.mean() * 100:>8.2f}%")
print(
    f"Std   {chr(177)}{cv_acc.std() * 100:>5.2f}%  {chr(177)}{cv_f1.std() * 100:>7.2f}%"
)

# ── FINAL MODEL + TEST SET ─────────────────────────────────────
class_counts_full = np.bincount(y_train, minlength=n_classes)
min_count_full = class_counts_full[class_counts_full > 0].min()
k_full = max(1, min(5, min_count_full - 1))

if min_count_full > 1:
    smote_full = SMOTE(k_neighbors=k_full, random_state=42)
    X_train_res, y_train_res = smote_full.fit_resample(X_train, y_train)
else:
    X_train_res, y_train_res = X_train, y_train

xgb = XGBClassifier(**xgb_params)
xgb.fit(X_train_res, y_train_res)

y_test_pred = xgb.predict(X_test)
y_test_prob = xgb.predict_proba(X_test)

print("\n" + "=" * 60)
print("  TEST SET RESULTS")
print("=" * 60)
print(
    f"  CV Macro-F1 (5-fold) : {cv_f1.mean() * 100:.2f}% +/- {cv_f1.std() * 100:.2f}%"
)
print(f"  Test Accuracy        : {accuracy_score(y_test, y_test_pred) * 100:.2f}%")
print(
    f"  Test Macro-F1        : {f1_score(y_test, y_test_pred, average='macro', zero_division=0) * 100:.2f}%"
)
print(
    f"  Test Weighted-F1     : {f1_score(y_test, y_test_pred, average='weighted', zero_division=0) * 100:.2f}%"
)
print("\nClassification Report (Test Set):")
print(
    classification_report(
        y_test, y_test_pred, target_names=class_names, zero_division=0
    )
)

# ── PLOTS ──────────────────────────────────────────────────────
# Confusion Matrix
fig, ax = plt.subplots(figsize=(8, 7))
cm = confusion_matrix(y_test, y_test_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
disp.plot(ax=ax, colorbar=True, cmap="Blues", values_format="d")
ax.set_title("Confusion Matrix - Stockwell + XGBoost\n(Test Set)", fontsize=13)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150, bbox_inches="tight"
)
plt.close()

# Per-class P/R/F1
prec = precision_score(y_test, y_test_pred, average=None, zero_division=0)
rec = recall_score(y_test, y_test_pred, average=None, zero_division=0)
f1s = f1_score(y_test, y_test_pred, average=None, zero_division=0)
x = np.arange(n_classes)
w = 0.25
fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(x - w, prec * 100, w, label="Precision", color="#1976D2")
ax.bar(x, rec * 100, w, label="Recall", color="#388E3C")
ax.bar(x + w, f1s * 100, w, label="F1-Score", color="#F57C00")
ax.set_xticks(x)
ax.set_xticklabels(class_names, fontsize=11)
ax.set_ylim(0, 115)
ax.set_ylabel("Score (%)", fontsize=12)
ax.set_title("Per-Class Precision, Recall & F1-Score (Test Set)", fontsize=13)
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "per_class_metrics.png"), dpi=150, bbox_inches="tight"
)
plt.close()

# ROC Curves
roc_colors = plt.cm.tab10(np.linspace(0, 1, n_classes))
fig, ax = plt.subplots(figsize=(8, 7))
for i, cn in enumerate(class_names):
    y_bin = (y_test == i).astype(int)
    if y_bin.sum() == 0:
        continue
    fpr, tpr, _ = roc_curve(y_bin, y_test_prob[:, i])
    ax.plot(
        fpr, tpr, lw=2, color=roc_colors[i], label=f"{cn} (AUC={auc(fpr, tpr):.3f})"
    )
ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate", fontsize=12)
ax.set_title("ROC Curves - One-vs-Rest (Test Set)", fontsize=13)
ax.legend(fontsize=9, loc="lower right")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_curves.png"), dpi=150, bbox_inches="tight")
plt.close()

# CV F1 per fold
fold_labels = [f"Fold {i + 1}" for i in range(len(cv_f1))]
colors = ["#2196F3" if s >= cv_f1.mean() else "#90CAF9" for s in cv_f1]
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(fold_labels, cv_f1 * 100, color=colors, edgecolor="white", width=0.5)
ax.axhline(
    cv_f1.mean() * 100,
    color="crimson",
    linestyle="--",
    linewidth=1.8,
    label=f"Mean Macro-F1 = {cv_f1.mean() * 100:.2f}%",
)
for bar, score in zip(bars, cv_f1):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.1,
        f"{score * 100:.2f}%",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )
ax.set_ylim(max(0, cv_f1.min() * 100 - 5), 105)
ax.set_ylabel("Macro F1 (%)", fontsize=12)
ax.set_title("5-Fold CV - Macro F1 per Fold", fontsize=13)
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "cv_f1_per_fold.png"), dpi=150, bbox_inches="tight"
)
plt.close()

# Stockwell Viz
fig, axes = plt.subplots(n_classes, 2, figsize=(14, 4 * n_classes))
if n_classes == 1:
    axes = axes[np.newaxis, :]
for row, cn in enumerate(class_names):
    idx = np.where(all_labels == cn)[0]
    if len(idx) == 0:
        continue
    beat = all_beats[idx[0]]
    st_mat = stockwell_transform(beat)
    t_axis = np.linspace(
        -WINDOW / SAMPLING_RATE * 1000, WINDOW / SAMPLING_RATE * 1000, len(beat)
    )
    axes[row, 0].plot(t_axis, beat, color="navy", lw=1.2)
    axes[row, 0].set_title(f"Class {cn} - ECG Beat", fontsize=10)
    axes[row, 0].set_xlabel("Time (ms)")
    axes[row, 0].set_ylabel("Amplitude")
    axes[row, 0].grid(True, alpha=0.3)
    im = axes[row, 1].imshow(
        st_mat,
        aspect="auto",
        origin="lower",
        cmap="hot",
        interpolation="nearest",
        extent=[
            -WINDOW / SAMPLING_RATE * 1000,
            WINDOW / SAMPLING_RATE * 1000,
            0,
            SAMPLING_RATE / 2,
        ],
    )
    axes[row, 1].set_title(f"Class {cn} - Stockwell Transform", fontsize=10)
    axes[row, 1].set_xlabel("Time (ms)")
    axes[row, 1].set_ylabel("Frequency (Hz)")
    plt.colorbar(im, ax=axes[row, 1])
plt.suptitle("Stockwell Transform - One Beat per Arrhythmia Class", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "stockwell_viz.png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"\nPlots saved to {OUTPUT_DIR}")

# ── 6. SHAP XAI ───────────────────────────────────────────────
print("\n" + "=" * 65)
print("  EXPLAINABLE AI (XAI) - SHAP Analysis")
print("=" * 65)

import shap

np.random.seed(42)
bg_size = min(200, len(X_train))
bg_idx = np.random.choice(len(X_train), bg_size, replace=False)
X_bg = X_train[bg_idx]

explainer = shap.TreeExplainer(xgb)
shap_vals_raw = explainer.shap_values(X_bg)

if isinstance(shap_vals_raw, list):
    shap_vals = np.stack(shap_vals_raw, axis=2)
elif shap_vals_raw.ndim == 3:
    shap_vals = shap_vals_raw
else:
    shap_vals = shap_vals_raw[:, :, np.newaxis]

shap_mean = np.abs(shap_vals).mean(axis=2)

plt.figure(figsize=(10, 8))
shap.summary_plot(
    shap_mean,
    X_bg,
    feature_names=feat_names,
    show=False,
    plot_type="dot",
    max_display=20,
)
plt.title("SHAP Beeswarm - Global Feature Importance", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "shap_beeswarm.png"), dpi=150, bbox_inches="tight")
plt.close()

plt.figure(figsize=(10, 7))
shap.summary_plot(
    shap_mean,
    X_bg,
    feature_names=feat_names,
    show=False,
    plot_type="bar",
    max_display=20,
)
plt.title("SHAP Bar Chart - Mean |SHAP| Value", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "shap_bar.png"), dpi=150, bbox_inches="tight")
plt.close()

n_plot = min(n_classes, 6)
pal = plt.cm.tab10(np.linspace(0, 1, n_classes))
fig, axes_p = plt.subplots(1, n_plot, figsize=(5 * n_plot, 6), constrained_layout=True)
if n_plot == 1:
    axes_p = [axes_p]
for c_idx in range(n_plot):
    sv_cls = shap_vals[:, :, c_idx]
    mean_abs = np.abs(sv_cls).mean(axis=0)
    top_k = np.argsort(mean_abs)[-10:][::-1]
    axes_p[c_idx].barh(
        [feat_names[i] for i in top_k],
        mean_abs[top_k],
        color=pal[c_idx],
        edgecolor="white",
    )
    axes_p[c_idx].set_title(
        f"Class: {class_names[c_idx]}", fontsize=11, fontweight="bold"
    )
    axes_p[c_idx].set_xlabel("Mean |SHAP value|")
    axes_p[c_idx].invert_yaxis()
fig.suptitle("Top-10 SHAP Features per Class", fontsize=14)
plt.savefig(
    os.path.join(OUTPUT_DIR, "shap_per_class.png"), dpi=150, bbox_inches="tight"
)
plt.close()

print("\n[XAI] Top-5 Most Important Features:")
top5_idx = np.argsort(np.abs(shap_vals).mean(axis=(0, 2)))[::-1][:5]
for rank, idx in enumerate(top5_idx, 1):
    print(
        f"  {rank}. {feat_names[idx]}  (mean |SHAP| = {np.abs(shap_vals).mean(axis=(0, 2))[idx]:.4f})"
    )

print(f"\nAll plots saved to {OUTPUT_DIR}")
print("\nDone!")
