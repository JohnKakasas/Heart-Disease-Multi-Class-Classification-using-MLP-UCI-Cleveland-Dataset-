import os
import numpy as np
import matplotlib.pyplot as plt
import neurolab as nl

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

SEED = 42
DATA_FILE = "processed.cleveland.data"

TEST_RATIO = 0.20
VAL_RATIO = 0.15

MISSING_STRATEGY = "impute"  # "impute" or "drop"

OVERSAMPLING = True
OVERSAMPLE_TARGET_RATIO = 0.75

HIDDEN_LAYERS = (8, 8)
LR = 0.03
MC = 0.3

MAX_EPOCHS = 10000
EVAL_EVERY = 50
PATIENCE_CHUNKS = 25

SOFT_LOW = 0.05
SOFT_HIGH = 0.95

NUM_CLASSES = 5

NUMERIC_IDX = [0, 3, 4, 7, 9]
CATEGORICAL_IDX = [1, 2, 5, 6, 8, 10, 11, 12]


def load_raw(path):
    # Φόρτωση δεδομένων και μετατροπή των '?' σε NaN
    return np.genfromtxt(path, delimiter=",", dtype=float, missing_values="?", filling_values=np.nan)


def class_counts(y):
    # Υπολογισμός πλήθους δειγμάτων ανά κλάση
    return {c: int(np.sum(y == c)) for c in range(NUM_CLASSES)}


def print_dist(title, y):
    # Εκτύπωση κατανομής κλάσεων
    print(title)
    counts = class_counts(y)
    for c in range(NUM_CLASSES):
        print(f"  Class {c}: {counts[c]}")


def drop_missing_rows(raw):
    # Αφαίρεση γραμμών που περιέχουν NaN
    cleaned = raw[~np.isnan(raw).any(axis=1)]
    X = cleaned[:, :-1]
    y = cleaned[:, -1].astype(int)
    return X, y


def impute_missing(raw):
    # Συμπλήρωση ελλιπών τιμών: numeric -> median, categorical -> mode
    data = raw.copy()
    X = data[:, :-1]
    y = data[:, -1].astype(int)

    for j in NUMERIC_IDX:
        col = X[:, j]
        median = np.nanmedian(col)
        col[np.isnan(col)] = median
        X[:, j] = col

    for j in CATEGORICAL_IDX:
        col = X[:, j]
        valid = col[~np.isnan(col)].astype(int)
        if valid.size == 0:
            mode = 0
        else:
            vals, cnts = np.unique(valid, return_counts=True)
            mode = int(vals[np.argmax(cnts)])
        col[np.isnan(col)] = mode
        X[:, j] = col

    return X, y


def random_oversample(X, y, seed=42, target_ratio=0.75):
    # Oversampling μόνο στο training set (deterministic με seed)
    rng = np.random.default_rng(seed)

    classes = np.unique(y)
    classes.sort()

    counts = np.array([np.sum(y == c) for c in classes])
    max_count = int(np.max(counts))
    target = int(np.ceil(target_ratio * max_count))

    X_out, y_out = [], []
    for c in classes:
        idx = np.where(y == c)[0]
        idx.sort()

        X_out.append(X[idx])
        y_out.append(y[idx])

        needed = target - len(idx)
        if needed > 0:
            extra = rng.choice(idx, size=needed, replace=True)
            X_out.append(X[extra])
            y_out.append(y[extra])

    X_new = np.vstack(X_out)
    y_new = np.concatenate(y_out)

    perm = rng.permutation(len(y_new))
    return X_new[perm], y_new[perm]


def fit_onehot_categories(X_train):
    # Κατηγορίες one-hot από το training set (αποφυγή leakage)
    cats = {}
    for j in CATEGORICAL_IDX:
        u = np.unique(X_train[:, j].astype(int))
        u.sort()
        cats[j] = u
    return cats


def transform_onehot(X, cats):
    # Εφαρμογή one-hot encoding στα categorical και διατήρηση numeric
    parts = [X[:, NUMERIC_IDX].astype(float)]

    for j in CATEGORICAL_IDX:
        v = X[:, j].astype(int)
        known = cats[j]
        oh = np.zeros((X.shape[0], len(known)))
        for k, c in enumerate(known):
            oh[:, k] = (v == c).astype(float)
        parts.append(oh)

    return np.concatenate(parts, axis=1)


def minmax_fit(X):
    # Παράμετροι min-max scaling από το training set
    xmin = X.min(axis=0)
    xmax = X.max(axis=0)
    den = np.where((xmax - xmin) == 0, 1.0, (xmax - xmin))
    return xmin, den


def minmax_transform(X, xmin, den):
    # Εφαρμογή min-max scaling
    return (X - xmin) / den


def one_hot_soft(y, low=0.05, high=0.95):
    # Soft one-hot targets για καλύτερη συμπεριφορά με LogSig + MSE
    T = np.full((len(y), NUM_CLASSES), low)
    T[np.arange(len(y)), y] = high
    return T


def create_network(n_inputs, hidden_layers=(8, 8), seed=42):
    # Δημιουργία feedforward neural network με LogSig σε όλα τα layers
    np.random.seed(seed)
    sizes = list(hidden_layers) + [NUM_CLASSES]

    net = nl.net.newff([[0, 1]] * n_inputs, sizes)

    for layer in net.layers:
        layer.transf = nl.trans.LogSig()
        layer.initf = nl.init.InitRand([-0.5, 0.5], 'wb')

    net.trainf = nl.train.train_gdm
    net.init()
    return net


def net_output(net, X):
    return np.asarray(net.sim(X))


def predict_class(net, X):
    return np.argmax(net_output(net, X), axis=1)


def train_mse(net, X, T):
    out = net_output(net, X)
    return float(np.mean((out - T) ** 2))


def snapshot_weights(net):
    snap = []
    for layer in net.layers:
        W, B = (layer.w, layer.b) if hasattr(layer, "w") else (layer.np["w"], layer.np["b"])
        snap.append((W.copy(), B.copy()))
    return snap


def restore_weights(net, snap):
    for layer, (Wc, Bc) in zip(net.layers, snap):
        if hasattr(layer, "w"):
            layer.w[:] = Wc
            layer.b[:] = Bc
        else:
            layer.np["w"][:] = Wc
            layer.np["b"][:] = Bc


def print_nan_report(raw):
    X = raw[:, :-1]
    y = raw[:, -1]
    total = raw.shape[0]
    nan_rows = int(np.isnan(raw).any(axis=1).sum())
    print("\nDATA QUALITY REPORT (raw)")
    print(f"  Total samples: {total}")
    print(f"  Rows with >=1 missing value: {nan_rows}")
    print("  Missing values per column (including target):")
    for j in range(raw.shape[1]):
        print(f"    Col {j:02d}: {int(np.isnan(raw[:, j]).sum())} missing")
    print(f"  Target NaNs: {int(np.isnan(y).sum())}")
    print(f"  Feature NaNs: {int(np.isnan(X).sum())}")


def print_preprocess_report(X_train, X_val, X_test, cats, xmin, den):
    print("\nPREPROCESSING REPORT")
    print(f"  Numeric feature idx: {NUMERIC_IDX}")
    print(f"  Categorical feature idx: {CATEGORICAL_IDX}")
    print("  One-hot categories per categorical feature:")
    for j in CATEGORICAL_IDX:
        print(f"    Feature {j:02d}: categories={cats[j].tolist()} (one-hot dims={len(cats[j])})")
    print(f"  Final input dimension after one-hot: {X_train.shape[1]}")
    print("  MinMax scaling fitted on TRAIN:")
    print(f"    xmin shape: {xmin.shape}, den shape: {den.shape}")
    print(f"    Any zero-den handled: {int(np.sum(den == 1.0))} columns have den=1.0 (constant in train)")


def print_model_report(n_inputs):
    print("\nMODEL CONFIGURATION")
    print(f"  Seed: {SEED}")
    print(f"  Inputs: {n_inputs}")
    print(f"  Hidden layers: {HIDDEN_LAYERS}")
    print(f"  Outputs: {NUM_CLASSES} classes (0..4)")
    print(f"  Transfer function: LogSig (sigmoid) in all layers")
    print(f"  Training algorithm: train_gdm (Gradient Descent with Momentum)")
    print(f"  Learning rate (lr): {LR}")
    print(f"  Momentum (mc): {MC}")
    print(f"  Max epochs: {MAX_EPOCHS}")
    print(f"  Evaluate every: {EVAL_EVERY} epochs")
    print(f"  Early stopping patience: {PATIENCE_CHUNKS} evaluation steps")
    print(f"  Soft targets: low={SOFT_LOW}, high={SOFT_HIGH}")


def train_with_early_stopping(net, Xtr, Ttr, Xval, yval):
    best_f1 = -1.0
    best_epoch = 0
    best_snap = snapshot_weights(net)
    no_improve = 0

    hist_epochs, hist_mse = [], []

    print("\nTRAINING LOG (detailed)")
    for epoch in range(EVAL_EVERY, MAX_EPOCHS + 1, EVAL_EVERY):
        net.train(Xtr, Ttr, epochs=EVAL_EVERY, show=0, lr=LR, mc=MC)

        mse = train_mse(net, Xtr, Ttr)
        y_pred = predict_class(net, Xval)

        f1_macro = f1_score(yval, y_pred, average="macro", zero_division=0)
        f1_weighted = f1_score(yval, y_pred, average="weighted", zero_division=0)
        acc = accuracy_score(yval, y_pred)

        hist_epochs.append(epoch)
        hist_mse.append(mse)

        print(
            f"  Epoch {epoch:5d} | Train MSE={mse:.6f} | "
            f"Val Acc={acc:.4f} | Val Macro-F1={f1_macro:.4f} | Val Weighted-F1={f1_weighted:.4f}"
        )

        if f1_macro > best_f1:
            best_f1 = f1_macro
            best_epoch = epoch
            best_snap = snapshot_weights(net)
            no_improve = 0
            print(f"    -> New best model (Macro-F1={best_f1:.4f}) saved.")
        else:
            no_improve += 1
            print(f"    -> No improvement counter: {no_improve}/{PATIENCE_CHUNKS}")
            if no_improve >= PATIENCE_CHUNKS:
                print("Early stopping: no validation improvement.")
                break

    restore_weights(net, best_snap)
    return best_f1, best_epoch, np.array(hist_epochs), np.array(hist_mse)


def print_final_metrics(name, y_true, y_pred):
    print(f"\n{name} METRICS (detailed)")
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Macro-F1: {f1_macro:.4f}")
    print(f"  Weighted-F1: {f1_weighted:.4f}")
    print("  Per-class report:")
    print(classification_report(y_true, y_pred, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    print("  Confusion matrix (counts):")
    for r in range(NUM_CLASSES):
        row_str = " ".join([f"{cm[r, c]:3d}" for c in range(NUM_CLASSES)])
        print(f"    True {r}: {row_str}")


def main():
    np.random.seed(SEED)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, DATA_FILE)

    raw = load_raw(data_path)
    print(f"Loaded: {DATA_FILE} | shape={raw.shape}")
    print(f"Data path: {data_path}")

    print_nan_report(raw)

    if MISSING_STRATEGY == "drop":
        X_raw, y = drop_missing_rows(raw)
        print("\nMissing strategy: drop rows with any NaN")
    else:
        X_raw, y = impute_missing(raw)
        print("\nMissing strategy: impute (median numeric, mode categorical)")

    print_dist("\nOverall class distribution (after missing handling):", y)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X_raw, y, test_size=TEST_RATIO, stratify=y, random_state=SEED
    )

    val_rel = VAL_RATIO / (1.0 - TEST_RATIO)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_rel, stratify=y_trainval, random_state=SEED + 1
    )

    print("\nSPLIT REPORT")
    print(f"  Train samples: {len(y_train)} ({len(y_train) / len(y):.2%})")
    print(f"  Val samples:   {len(y_val)} ({len(y_val) / len(y):.2%})")
    print(f"  Test samples:  {len(y_test)} ({len(y_test) / len(y):.2%})")
    print_dist("  Train distribution (before oversampling):", y_train)
    print_dist("  Val distribution:", y_val)
    print_dist("  Test distribution:", y_test)

    if OVERSAMPLING:
        X_train, y_train = random_oversample(X_train, y_train, seed=SEED, target_ratio=OVERSAMPLE_TARGET_RATIO)
        print(f"\nOversampling: enabled (train only), target_ratio={OVERSAMPLE_TARGET_RATIO}")
        print_dist("  Train distribution (after oversampling):", y_train)
    else:
        print("\nOversampling: disabled")

    cats = fit_onehot_categories(X_train)
    Xtr = transform_onehot(X_train, cats)
    Xval = transform_onehot(X_val, cats)
    Xte = transform_onehot(X_test, cats)

    xmin, den = minmax_fit(Xtr)
    Xtr = minmax_transform(Xtr, xmin, den)
    Xval = minmax_transform(Xval, xmin, den)
    Xte = minmax_transform(Xte, xmin, den)

    print_preprocess_report(Xtr, Xval, Xte, cats, xmin, den)

    Ttr = one_hot_soft(y_train, low=SOFT_LOW, high=SOFT_HIGH)

    print_model_report(n_inputs=Xtr.shape[1])

    net = create_network(n_inputs=Xtr.shape[1], hidden_layers=HIDDEN_LAYERS, seed=SEED)

    best_f1, best_epoch, hist_epochs, hist_mse = train_with_early_stopping(net, Xtr, Ttr, Xval, y_val)
    print(f"\nBest validation Macro-F1: {best_f1:.4f} at epoch {best_epoch}")

    y_val_pred = predict_class(net, Xval)
    y_test_pred = predict_class(net, Xte)

    print_final_metrics("VALIDATION", y_val, y_val_pred)
    print_final_metrics("TEST", y_test, y_test_pred)

    plt.figure(figsize=(9, 4))
    plt.plot(hist_epochs, hist_mse)
    plt.xlabel("Epochs")
    plt.ylabel("Training Error (MSE)")
    plt.title("Training Error Progression (MSE)")
    plt.grid(True)

    cm = confusion_matrix(y_test, y_test_pred, labels=list(range(NUM_CLASSES)))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, values_format="d")
    ax.set_title("Confusion Matrix – Test Set")

    plt.show()


if __name__ == "__main__":
    main()
