# IoT intrusion detection on CICIoT2023-1M, tuned so the final model fits an
# STM32F091RC (Cortex-M0, no FPU): int8 only, <= 10k params, <= 9.8 KB RAM.
# The whole thing is one script on purpose so it can be rerun top to bottom.
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
import warnings
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Tuple, Optional

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
import tf_keras  # tfmot still needs Keras 2, so both stages run on tf_keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    OneHotEncoder, LabelEncoder, QuantileTransformer, StandardScaler, MinMaxScaler,
    MaxAbsScaler, RobustScaler, Normalizer,
)
from sklearn.metrics import (
    classification_report, accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, precision_recall_curve,
    average_precision_score,
)

SEED = 42
FEATURES = 46  # only a fallback default; the real count comes from the CSV
CLASSES = 8
PARAM_BUDGET = 10_000
MEM_BUDGET_KB = 9.8
FLASH_BUDGET_KB = 128.0
MIN_ACCURACY = 0.90

DEFAULT_HIDDEN = (96, 32)
DEFAULT_DROPOUT = 0.15

# All of these stay under the 10k param budget; checked at build time.
SEARCH_SPACE = [
    {"hidden": (96, 32),     "dropout": 0.15, "lr": 1e-3},
    {"hidden": (128, 24),    "dropout": 0.15, "lr": 1e-3},
    {"hidden": (112, 32),    "dropout": 0.15, "lr": 1e-3},
    {"hidden": (96, 48),     "dropout": 0.20, "lr": 1e-3},
    {"hidden": (96, 32, 16), "dropout": 0.15, "lr": 1e-3},
    {"hidden": (80, 48),     "dropout": 0.20, "lr": 1e-3},
    {"hidden": (64, 48, 16), "dropout": 0.15, "lr": 1e-3},
    {"hidden": (128,),       "dropout": 0.10, "lr": 1e-3},
    {"hidden": (64, 32),     "dropout": 0.10, "lr": 1e-3},
]

LOG_PATH = "run.log"
_log_fh = None

def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line)
    global _log_fh
    if _log_fh is not None:
        _log_fh.write(line + "\n")
        _log_fh.flush()

def set_seed(seed: int = SEED) -> None:
    # plain, boring reproducibility
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

def banner(title: str) -> None:
    log("=" * 78)
    log(title)
    log("=" * 78)

def count_params(model: tf.keras.Model) -> int:
    # only count weights that get stored as int8 (skip quant metadata)
    return int(sum(int(np.prod(w.shape)) for w in model.weights if "quant" not in w.name.lower()))

def model_memory_kb(n_params: int) -> float:
    return n_params / 1024.0

@dataclass
class RunConfig:
    data: str = "CICIoT2023-1M.csv"
    team: str = "TEAM"
    epochs_float: int = 60
    epochs_qat: int = 60
    batch: int = 512
    val_size: float = 0.10
    test_size: float = 0.10
    do_search: bool = False
    search_trials: int = 8
    search_epochs: int = 12
    fast: bool = False
    use_class_weight: bool = True
    baseline_sample: int = 200_000
    scaler: str = "minmax"
    imbalance: str = "none"      # none/random/smote/svm/kmeans/adasyn
    features: str = "none"       # none/pca/lda/variance/rfe/sfs/importance
    feat_components: int = 32
    l2: float = 0.0              # weight decay on the dense kernels
    lr_schedule: str = "plateau"  # plateau/step/none
    quant: str = "qat"           # qat/ptq/both

    def apply_fast(self) -> None:
        if self.fast:
            self.epochs_float = 8
            self.epochs_qat = 4
            self.search_epochs = 3
            self.baseline_sample = 40_000
            self.search_trials = min(self.search_trials, 4)
            log("[fast] Running in FAST/smoke mode (won't reach final accuracy).")

def load_data(path: str) -> pd.DataFrame:
    """Read the CSV and drop the few columns we never use."""
    if not os.path.exists(path):
        sys.exit(f"[ERROR] Dataset not found: {path}\n"
                 f"        Download CICIoT2023-1M.csv or pass --data PATH")
    log(f"Loading dataset: {path}  ({os.path.getsize(path)/1e6:.1f} MB)")
    df = pd.read_csv(path)
    log(f"Raw shape: {df.shape}")

    for col in ("Timestamp", "timestamp", "Flow ID", "Unnamed: 0"):
        if col in df.columns:
            df = df.drop(columns=[col])
            log(f"Dropped column: {col}")

    if "label" not in df.columns:
        sys.exit("[ERROR] Column 'label' not found.")

    n_na = int(df.isna().sum().sum())
    if n_na:
        log(f"Dropping {n_na} NaN cells' rows.")
        df = df.dropna()
    log(f"Clean shape: {df.shape} | features={df.shape[1]-1}")
    return df

def dataset_audit(df: pd.DataFrame, out_csv: str = "class_distribution.csv") -> None:
    """Save/plot the class balance so the imbalance is on record."""
    banner("DATASET AUDIT")
    vc = df["label"].value_counts()
    dist = pd.DataFrame({"class": vc.index, "count": vc.values})
    dist["percent"] = (dist["count"] / len(df) * 100).round(3)
    log("\n" + dist.to_string(index=False))
    dist.to_csv(out_csv, index=False)
    log(f"Wrote {out_csv}")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(dist["class"].astype(str), dist["count"])
    ax.set_title("Class distribution (CICIoT2023-1M)")
    ax.set_ylabel("samples")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("class_distribution.png", dpi=120)
    plt.close(fig)
    log("Wrote class_distribution.png")

class Preprocessor:
    """Scaler fitted on the train split only, so nothing leaks into val/test.

    the lab mentions the whole menu (minmax, maxabs, standardization, robust,
    quantile, l1/l2/max) so all of them are here. minmax stays the default
    because a [0,1] range maps cleanly onto the int8 grid; quantile looked
    fine in float but cost ~12 points once exported to int8.
    """

    def __init__(self, kind: str = "minmax"):
        self.kind = kind
        self.qt = QuantileTransformer(output_distribution="normal",
                                      n_quantiles=1000, random_state=SEED)
        self.ss = StandardScaler()
        self.mm = MinMaxScaler(feature_range=(0.0, 1.0))
        self.mas = MaxAbsScaler()
        self.rs = RobustScaler()
        self.n_l1 = Normalizer(norm="l1")
        self.n_l2 = Normalizer(norm="l2")
        self.n_max = Normalizer(norm="max")

    def _scaler(self):
        return {
            "quantile": self.qt, "standard": self.ss, "minmax": self.mm,
            "maxabs": self.mas, "robust": self.rs,
            "l1": self.n_l1, "l2": self.n_l2, "max": self.n_max,
        }[self.kind]

    def fit(self, X):
        self._scaler().fit(X)
        return self

    def transform(self, X):
        return self._scaler().transform(X).astype(np.float32)

    def fit_transform(self, X):
        return self.fit(X).transform(X)

def preprocess(df: pd.DataFrame, val_size=0.1, test_size=0.1, scaler: str = "minmax") -> dict:
    """Stratified split + scaling + class weights."""
    banner("PREPROCESSING")
    X = df.drop(columns=["label"]).astype(np.float32).values
    y = df["label"].to_numpy().astype(str)

    class_names = sorted(pd.unique(y).tolist())
    log(f"Classes ({len(class_names)}): {class_names}")

    enc = OneHotEncoder(sparse_output=False, categories=[class_names])
    y_onehot = enc.fit_transform(y.reshape(-1, 1)).astype(np.float32)
    le = LabelEncoder().fit(class_names)
    y_int = le.transform(y).astype(np.int64)

    X_tr, X_tmp, y_tr, y_tmp, yi_tr, yi_tmp = train_test_split(
        X, y_onehot, y_int, test_size=val_size + test_size,
        random_state=SEED, stratify=y_int)
    rel_test = test_size / (val_size + test_size)
    X_val, X_te, y_val, y_te, yi_val, yi_te = train_test_split(
        X_tmp, y_tmp, yi_tmp, test_size=rel_test, random_state=SEED, stratify=yi_tmp)

    pp = Preprocessor(scaler)
    X_tr = pp.fit_transform(X_tr)
    X_val = pp.transform(X_val)
    X_te = pp.transform(X_te)

    log(f"Train {X_tr.shape} | Val {X_val.shape} | Test {X_te.shape}")

    counts = np.bincount(yi_tr, minlength=len(class_names)).astype(np.float64)
    cw = counts.sum() / (len(class_names) * counts)
    class_weight = {i: float(w) for i, w in enumerate(cw)}
    log("Class weights: " + ", ".join(f"{class_names[i]}={cw[i]:.3f}"
                                       for i in range(len(class_names))))

    return dict(
        X_tr=X_tr, X_val=X_val, X_te=X_te,
        y_tr=y_tr, y_val=y_val, y_te=y_te,
        yi_tr=yi_tr, yi_val=yi_val, yi_te=yi_te,
        class_names=class_names, class_weight=class_weight, preprocessor=pp,
        n_features=X_tr.shape[1],
    )

def run_baselines(data: dict, sample: int) -> Dict[str, dict]:
    """A few classic models purely as a reference point for the MLP."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.neighbors import KNeighborsClassifier

    banner("CLASSICAL ML BASELINES")
    X_tr, yi_tr = data["X_tr"], data["yi_tr"]
    X_te, yi_te = data["X_te"], data["yi_te"]

    n = min(sample, len(X_tr))
    idx = np.random.RandomState(SEED).choice(len(X_tr), n, replace=False)
    Xb, yb = X_tr[idx], yi_tr[idx]
    log(f"Baseline train sample: {n}")

    models = {
        "LogReg": LogisticRegression(max_iter=1000, n_jobs=-1),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=24,
                                               n_jobs=-1, random_state=SEED),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=200, max_depth=24,
                                           n_jobs=-1, random_state=SEED),
        "HistGB": HistGradientBoostingClassifier(max_iter=120, random_state=SEED),
    }
    knn_n = min(40_000, n)
    k_idx = np.random.RandomState(SEED).choice(n, knn_n, replace=False)
    models["KNN(k=5)"] = ("knn", Xb[k_idx], yb[k_idx])

    results = {}
    for name, m in models.items():
        try:
            t = time.time()
            if isinstance(m, tuple):
                _, mk, my = m
                mk_ = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
                mk_.fit(mk, my)
                pred = mk_.predict(X_te)
            else:
                m.fit(Xb, yb)
                pred = m.predict(X_te)
            acc = accuracy_score(yi_te, pred)
            f1m = f1_score(yi_te, pred, average="macro")
            results[name] = {"acc": acc, "f1_macro": f1m, "sec": round(time.time() - t, 1)}
            log(f"  {name:14s} acc={acc*100:6.2f}%  macro-F1={f1m*100:6.2f}%  ({results[name]['sec']}s)")
        except Exception as e:
            log(f"  {name:14s} FAILED: {e}")
    return results

def balance_training_set(data: dict, method: str, max_per_class: int = 200_000) -> dict:
    """Even out the minority classes on the train split only.

    the lab lists a whole family of oversamplers, so let the caller pick one:
    random is a plain resample, the smote/svm/kmeans variants synthesise new
    points, and adasyn focuses on the hard-to-learn minority samples. if
    imbalanced-learn isn't around we just fall back to random.
    """
    if method == "none":
        return data

    X, yi = data["X_tr"], data["yi_tr"]
    n_classes = len(data["class_names"])
    counts = np.bincount(yi, minlength=n_classes)
    target = min(int(counts.max()), max_per_class)
    log(f"Balancing train set: method={method}, target/class={target} "
        f"(from min={counts.min()}, max={counts.max()})")

    rng = np.random.RandomState(SEED)

    if method == "random":
        idx_parts = []
        for c in range(n_classes):
            ci = np.where(yi == c)[0]
            if len(ci) == 0:
                continue
            if len(ci) < target:
                extra = rng.choice(ci, target - len(ci), replace=True)
                ci = np.concatenate([ci, extra])
            idx_parts.append(ci)
        idx = np.concatenate(idx_parts)
        rng.shuffle(idx)
        Xi, yi_new = X[idx], yi[idx]
    else:
        try:
            from imblearn.over_sampling import (
                BorderlineSMOTE, SVMSMOTE, KMeansSMOTE, ADASYN,
            )
        except ImportError:
            log("  [WARN] imbalanced-learn not installed; falling back to random.")
            return balance_training_set(data, "random", max_per_class)
        samplers = {
            "smote": BorderlineSMOTE(random_state=SEED, k_neighbors=5),
            "borderline": BorderlineSMOTE(random_state=SEED, k_neighbors=5),
            "svm": SVMSMOTE(random_state=SEED, k_neighbors=5),
            "kmeans": KMeansSMOTE(random_state=SEED),
            "adasyn": ADASYN(random_state=SEED),
        }
        sampler = samplers.get(method, BorderlineSMOTE(random_state=SEED, k_neighbors=5))
        # keep the majority classes untouched; only lift the minorities to target
        strategy = {c: min(int(counts[c]), target) for c in range(n_classes) if counts[c] > 0}
        try:
            sampler.set_params(sampling_strategy=strategy)
        except Exception:
            pass
        Xi, yi_new = sampler.fit_resample(X, yi)

    Xi = Xi.astype(np.float32)
    log(f"  Train after balancing: {Xi.shape} "
        f"counts={np.bincount(yi_new, minlength=n_classes).tolist()}")

    # yi_new already holds the integer label ids, so one-hot is a direct lookup
    y_new = np.eye(n_classes, dtype=np.float32)[yi_new]
    out = dict(data)
    out.update(X_tr=Xi, y_tr=y_new, yi_tr=yi_new.astype(np.int64))
    return out

def feature_transform(data: dict, method: str, n_components: int = 32) -> dict:
    """Feature engineering on the train split (the lab's optional step).

    pca/lda extract new axes, the rest select columns: variance threshold,
    rfe and forward sfs wrap a logistic regression, importance grabs the
    median-ranked features from a random forest. the fitted transformer is
    then pushed onto val/test so nothing leaks.
    """
    if method == "none":
        return data

    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.feature_selection import (
        VarianceThreshold, RFE, SequentialFeatureSelector, SelectFromModel,
    )
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier

    X, yi = data["X_tr"], data["yi_tr"]
    n_features = X.shape[1]
    n_classes = len(data["class_names"])
    log(f"Feature engineering: method={method} (in dim={n_features})")

    if method == "pca":
        nc = min(n_components, n_features, len(np.unique(yi)))
        eng = PCA(n_components=nc, random_state=SEED).fit(X, yi)
        name = f"PCA({nc})"
    elif method == "lda":
        nc = min(n_components, n_features, n_classes - 1)
        eng = LinearDiscriminantAnalysis(n_components=nc).fit(X, yi)
        name = f"LDA({nc})"
    elif method == "variance":
        eng = VarianceThreshold(threshold=1e-6).fit(X, yi)
        name = f"VarianceThreshold -> {int(eng.get_support().sum())} feats"
    elif method == "rfe":
        eng = RFE(LogisticRegression(max_iter=500, n_jobs=-1),
                  n_features_to_select=max(8, n_features // 2)).fit(X, yi)
        name = f"RFE -> {int(eng.get_support().sum())} feats"
    elif method == "sfs":
        eng = SequentialFeatureSelector(
            LogisticRegression(max_iter=500, n_jobs=-1),
            n_features_to_select=max(8, n_features // 2), direction="forward",
            n_jobs=-1).fit(X, yi)
        name = f"SFS -> {int(eng.get_support().sum())} feats"
    elif method == "importance":
        eng = SelectFromModel(
            RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED),
            threshold="median").fit(X, yi)
        name = f"Importance -> {int(eng.get_support().sum())} feats"
    else:
        log(f"  [WARN] unknown feature method '{method}'; keeping raw features.")
        return data

    X_tr2 = eng.transform(X).astype(np.float32)
    X_val2 = eng.transform(data["X_val"]).astype(np.float32)
    X_te2 = eng.transform(data["X_te"]).astype(np.float32)

    log(f"  {name}: new dim={X_tr2.shape[1]}")
    out = dict(data)
    out.update(X_tr=X_tr2, X_val=X_val2, X_te=X_te2, n_features=X_tr2.shape[1])
    return out

def _build_mlp_on(km, hidden, dropout, n_features, n_classes, l2: float = 0.0):
    reg = km.regularizers.l2(l2) if l2 and l2 > 0 else None
    m = km.Sequential(name="ids_mlp")
    m.add(km.layers.Input(shape=(n_features,)))
    for i, h in enumerate(hidden):
        m.add(km.layers.Dense(h, activation="relu", name=f"dense_{i}",
                              kernel_regularizer=reg))
        if dropout and i < len(hidden) - 1:
            m.add(km.layers.Dropout(dropout, name=f"drop_{i}"))
    m.add(km.layers.Dense(n_classes, activation="softmax", name="output",
                          kernel_regularizer=reg))
    return m

def build_mlp(hidden=DEFAULT_HIDDEN, dropout=DEFAULT_DROPOUT,
              n_features=FEATURES, n_classes=CLASSES, l2: float = 0.0):
    # everything is built on tf_keras so weights transfer cleanly into QAT
    return build_mlp_tfkeras(hidden, dropout, n_features, n_classes, l2)

def build_mlp_tfkeras(hidden=DEFAULT_HIDDEN, dropout=DEFAULT_DROPOUT,
                      n_features=FEATURES, n_classes=CLASSES, l2: float = 0.0):
    return _build_mlp_on(tf_keras, hidden, dropout, n_features, n_classes, l2)

def lr_schedule(epoch, lr):
    """Step decay: multiply by 0.5 every 20 epochs (learning-rate schedule)."""
    if (epoch + 1) % 20 == 0:
        return lr * 0.5
    return lr

def compile_model(m, lr: float):
    m.compile(
        optimizer=tf_keras.optimizers.Adam(learning_rate=lr),
        loss=tf_keras.losses.CategoricalCrossentropy(from_logits=False),
        metrics=["accuracy"],
    )
    return m

def budget_report(params: int) -> bool:
    mem = model_memory_kb(params)
    ok = params <= PARAM_BUDGET and mem <= MEM_BUDGET_KB + 0.05
    flag = "OK " if ok else "OVER"
    log(f"  [{flag}] params={params}  int8_mem={mem:.2f} KB  "
        f"(budget {PARAM_BUDGET} params / {MEM_BUDGET_KB} KB)")
    return ok

def architecture_search(data: dict, cfg: RunConfig) -> dict:
    banner("ARCHITECTURE SEARCH (within parameter budget)")
    space = [c for c in SEARCH_SPACE
             if count_params(build_mlp(c["hidden"], c["dropout"],
                                       n_features=data["n_features"])) <= PARAM_BUDGET]
    if cfg.search_trials < len(space):
        space = random.Random(SEED).sample(space, cfg.search_trials)

    es = tf_keras.callbacks.EarlyStopping(monitor="val_loss", patience=4,
                                          restore_best_weights=True, verbose=0)
    rows = []
    for i, cand in enumerate(space):
        m = build_mlp(cand["hidden"], cand["dropout"], n_features=data["n_features"])
        p = count_params(m)
        compile_model(m, cand["lr"])
        h = m.fit(data["X_tr"], data["y_tr"],
                  validation_data=(data["X_val"], data["y_val"]),
                  epochs=cfg.search_epochs, batch_size=cfg.batch,
                  callbacks=[es], verbose=0,
                  class_weight=data["class_weight"] if cfg.use_class_weight else None)
        vp = np.argmax(m.predict(data["X_val"], verbose=0), axis=1)
        vf1 = f1_score(data["yi_val"], vp, average="macro")
        va = accuracy_score(data["yi_val"], vp)
        rows.append({"hidden": "-".join(map(str, cand["hidden"])),
                     "dropout": cand["dropout"], "lr": cand["lr"],
                     "params": p, "val_acc": va, "val_f1": vf1})
        log(f"  #{i+1} {rows[-1]['hidden']:>12s} drop={cand['dropout']} "
            f"params={p:5d}  val_acc={va*100:5.2f}%  val_F1={vf1*100:5.2f}%")

    res = pd.DataFrame(rows).sort_values("val_f1", ascending=False)
    res.to_csv("search_results.csv", index=False)
    log("Wrote search_results.csv")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(res["hidden"], res["val_f1"], label="val macro-F1")
    ax.set_ylabel("val macro-F1"); ax.set_title("Architecture search")
    plt.xticks(rotation=45, ha="right"); plt.tight_layout()
    plt.savefig("search_results.png", dpi=120); plt.close(fig)
    log("Wrote search_results.png")

    best_name = res.iloc[0]["hidden"]
    for c in SEARCH_SPACE:
        if "-".join(map(str, c["hidden"])) == best_name:
            log(f"Best architecture: {best_name}")
            return c
    return {"hidden": DEFAULT_HIDDEN, "dropout": DEFAULT_DROPOUT, "lr": 1e-3}

def train_float(data: dict, cfg: RunConfig, arch: dict):
    banner("FLOAT MLP TRAINING")
    model = build_mlp(arch["hidden"], arch["dropout"], n_features=data["n_features"],
                      l2=cfg.l2)
    n_params = count_params(model)
    model.summary(print_fn=log)
    budget_report(n_params)
    if cfg.l2 > 0:
        log(f"L2 weight decay (lambda) = {cfg.l2}")
    log(f"LR schedule: {cfg.lr_schedule}")

    compile_model(model, arch["lr"])
    callbacks = [
        tf_keras.callbacks.EarlyStopping(monitor="val_loss", patience=8,
                                         restore_best_weights=True, verbose=1),
        tf_keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=3, min_lr=1e-5, verbose=1),
    ]
    if cfg.lr_schedule == "step":
        callbacks.append(tf_keras.callbacks.LearningRateScheduler(lr_schedule, verbose=1))
    hist = model.fit(
        data["X_tr"], data["y_tr"],
        validation_data=(data["X_val"], data["y_val"]),
        epochs=cfg.epochs_float, batch_size=cfg.batch,
        callbacks=callbacks, verbose=2,
        class_weight=data["class_weight"] if cfg.use_class_weight else None,
    )
    plot_history(hist, "Float MLP", "curve_float.png")
    return model, hist, n_params

def train_qat(data: dict, cfg: RunConfig, base_model, arch: dict):
    """Fine-tune with fake-quant so int8 inference keeps the float accuracy."""
    banner("QUANTIZATION-AWARE TRAINING (QAT)")
    try:
        import tensorflow_model_optimization as tfmot
    except ImportError:
        sys.exit("[ERROR] pip install tensorflow-model-optimization")

    qat = build_mlp_tfkeras(arch["hidden"], arch["dropout"], n_features=data["n_features"],
                            l2=cfg.l2)
    qat.set_weights(base_model.get_weights())
    with tfmot.quantization.keras.quantize_scope():
        qat = tfmot.quantization.keras.quantize_model(qat)
    qat_lr = min(2e-4, arch["lr"] * 0.2)
    compile_model(qat, qat_lr)
    log(f"QAT learning rate: {qat_lr}")

    trainable = int(sum(int(np.prod(w.shape)) for w in qat.trainable_weights))
    nontrainable = int(sum(int(np.prod(w.shape)) for w in qat.non_trainable_weights))
    log(f"QAT trainable weights      : {trainable}")
    log(f"QAT non-trainable (observers): {nontrainable}")
    log("  -> Non-trainable params are the FakeQuant observers that store")
    log("     per-tensor min/max (EMA) used to compute scale & zero-point.")

    hist = qat.fit(
        data["X_tr"], data["y_tr"],
        validation_data=(data["X_val"], data["y_val"]),
        epochs=cfg.epochs_qat, batch_size=cfg.batch,
        callbacks=[tf_keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=15, restore_best_weights=True, verbose=1)],
        verbose=2,
        class_weight=data["class_weight"] if cfg.use_class_weight else None,
    )
    plot_history(hist, "QAT MLP", "curve_qat.png")
    return qat, hist, nontrainable

def export_ptq(base_model, data: dict, path: str) -> float:
    """Post-training quantization: quantize the float model with no retraining.

    the other half of the QAT/PTQ pair from the slides. cheaper to run, but
    in practice it lands a touch below QAT on this dataset.
    """
    banner("TFLITE POST-TRAINING QUANTIZATION (PTQ)")
    X_tr = data["X_tr"]

    def rep_dataset():
        per = max(1, 1500 // max(1, len(data["class_names"])))
        idx = []
        for c in range(len(data["class_names"])):
            ci = np.where(data["yi_tr"] == c)[0]
            if len(ci):
                idx.extend(np.random.RandomState(SEED + c).choice(
                    ci, min(per, len(ci)), replace=False).tolist())
        idx = np.array(idx)
        np.random.RandomState(SEED).shuffle(idx)
        for i in idx:
            yield [X_tr[i:i + 1].astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_keras_model(base_model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_dataset
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tfl = conv.convert()

    with open(path, "wb") as f:
        f.write(tfl)
    kb = os.path.getsize(path) / 1024
    log(f"Saved {path} ({kb:.2f} KB) [PTQ]")
    return kb

def plot_history(hist, title: str, out_png: str) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(hist.history["loss"], label="train")
    ax[0].plot(hist.history["val_loss"], label="val")
    ax[0].set_title(f"{title} - Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(hist.history["accuracy"], label="train")
    ax[1].plot(hist.history["val_accuracy"], label="val")
    ax[1].set_title(f"{title} - Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    plt.tight_layout(); plt.savefig(out_png, dpi=120); plt.close(fig)
    log(f"Wrote {out_png}")

def evaluate(model, data: dict, name: str, tag: str, report_file: str | None = None):
    probs = model.predict(data["X_te"], batch_size=1024, verbose=0)
    pred = np.argmax(probs, axis=1)
    yi_te = data["yi_te"]

    acc = accuracy_score(yi_te, pred)
    f1m = f1_score(yi_te, pred, average="macro")
    prec = precision_score(yi_te, pred, average="macro", zero_division=0)
    rec = recall_score(yi_te, pred, average="macro", zero_division=0)

    log(f"\n=== {name} ===")
    log(f"  Accuracy    : {acc*100:.2f}%")
    log(f"  Macro F1    : {f1m*100:.2f}%")
    log(f"  Macro Prec  : {prec*100:.2f}%")
    log(f"  Macro Recall: {rec*100:.2f}%")

    rep = classification_report(yi_te, pred,
                                target_names=[str(c) for c in data["class_names"]],
                                zero_division=0)
    log("\n" + rep)
    if report_file:
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(f"# {name}\nAccuracy={acc:.4f} F1m={f1m:.4f}\n\n{rep}")

    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(
        yi_te, pred, display_labels=[str(c) for c in data["class_names"]],
        xticks_rotation=45, ax=ax, colorbar=False)
    ax.set_title(f"{name} - Confusion Matrix (Test)")
    plt.tight_layout(); plt.savefig(f"cm_{tag}.png", dpi=120); plt.close(fig)

    return {"probs": probs, "pred": pred, "acc": acc, "f1_macro": f1m,
            "precision": prec, "recall": rec}

def plot_roc_pr(probs: np.ndarray, yi_te: np.ndarray, class_names, tag: str, title: str):
    n = len(class_names)
    y_oh = np.eye(n)[yi_te]

    fig, ax = plt.subplots(figsize=(8, 7))
    for i in range(n):
        fpr, tpr, _ = roc_curve(y_oh[:, i], probs[:, i])
        ax.plot(fpr, tpr, lw=1.5, label=f"{class_names[i]} (AUC={auc(fpr,tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title(f"{title} - ROC (macro OvR)")
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout(); plt.savefig(f"roc_{tag}.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 7))
    for i in range(n):
        pr, rc, _ = precision_recall_curve(y_oh[:, i], probs[:, i])
        ap = average_precision_score(y_oh[:, i], probs[:, i])
        ax.plot(rc, pr, lw=1.5, label=f"{class_names[i]} (AP={ap:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(f"{title} - Precision-Recall (OvR)")
    ax.legend(fontsize=8, loc="best")
    plt.tight_layout(); plt.savefig(f"pr_{tag}.png", dpi=120); plt.close(fig)
    log(f"Wrote roc_{tag}.png, pr_{tag}.png")

def export_tflite(qat_model, data: dict, path: str) -> float:
    """Convert to a fully-integer int8 .tflite for the MCU."""
    banner("TFLITE FULL-INT8 EXPORT")
    import tensorflow_model_optimization as tfmot
    X_tr = data["X_tr"]

    def rep_dataset():
        per = max(1, 1500 // max(1, len(data["class_names"])))
        idx = []
        # class-balanced calibration set; keeps the small classes from being
        # drowned out when the activation ranges are estimated
        for c in range(len(data["class_names"])):
            ci = np.where(data["yi_tr"] == c)[0]
            if len(ci):
                idx.extend(np.random.RandomState(SEED + c).choice(
                    ci, min(per, len(ci)), replace=False).tolist())
        idx = np.array(idx)
        np.random.RandomState(SEED).shuffle(idx)
        for i in idx:
            yield [X_tr[i:i + 1].astype(np.float32)]

    def make_converter():
        conv = tf.lite.TFLiteConverter.from_keras_model(qat_model)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = rep_dataset
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
        try:
            conv._experimental_disable_per_channel = False
        except Exception:
            pass
        return conv

    def make_converter_savedmodel():
        import tempfile, shutil
        # saving inside quantize_scope is what preserves the QAT ranges;
        # converting the in-memory model instead silently falls back to plain PTQ
        # (and TF chokes on the non-ASCII path, hence the temp dir)
        saved_dir = os.path.join(tempfile.gettempdir(), "ciciot_qat_savedmodel")
        if os.path.isdir(saved_dir):
            shutil.rmtree(saved_dir, ignore_errors=True)
        with tfmot.quantization.keras.quantize_scope():
            tf.saved_model.save(qat_model, saved_dir)
        conv = tf.lite.TFLiteConverter.from_saved_model(saved_dir)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = rep_dataset
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
        return conv

    tfl = None
    for builder, name in ((make_converter_savedmodel, "from_saved_model (QAT)"),
                          (make_converter, "from_keras_model")):
        try:
            log(f"  trying conversion via {name} ...")
            tfl = builder().convert()
            log(f"  conversion OK via {name}")
            break
        except Exception as e:
            log(f"  conversion via {name} failed: {type(e).__name__}: {e}")
    if tfl is None:
        sys.exit("[ERROR] TFLite conversion failed with all strategies.")

    with open(path, "wb") as f:
        f.write(tfl)

    kb = os.path.getsize(path) / 1024
    log(f"Saved {path} ({kb:.2f} KB)")
    if kb > FLASH_BUDGET_KB:
        log(f"[WARN] Exceeds Flash budget ({FLASH_BUDGET_KB} KB)!")
    else:
        log(f"OK: fits Flash ({FLASH_BUDGET_KB} KB).")
    return kb

def verify_tflite(path: str, data: dict) -> dict:
    """Run the exported model with the int8 interpreter to confirm accuracy."""
    banner("TFLITE INT8 VERIFICATION")
    interp = tf.lite.Interpreter(model_path=path)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    log(f"Input : {inp['dtype']} {inp['shape']} q={inp['quantization']}")
    log(f"Output: {out['dtype']} {out['shape']} q={out['quantization']}")

    in_scale, in_zp = inp["quantization"]
    X_te = data["X_te"]
    preds = np.empty((len(X_te), out["shape"][-1]), dtype=np.float32)
    for i in range(len(X_te)):
        xq = np.round(X_te[i:i + 1] / in_scale + in_zp).astype(np.int8)
        interp.set_tensor(inp["index"], xq)
        interp.invoke()
        raw = interp.get_tensor(out["index"])[0]
        o_scale, o_zp = out["quantization"]
        preds[i] = (raw.astype(np.float32) - o_zp) * o_scale

    pred = np.argmax(preds, axis=1)
    acc = accuracy_score(data["yi_te"], pred)
    f1m = f1_score(data["yi_te"], pred, average="macro")
    log(f"TFLite int8 Accuracy : {acc*100:.2f}%")
    log(f"TFLite int8 Macro-F1 : {f1m*100:.2f}%")
    return {"probs": preds, "pred": pred, "acc": acc, "f1_macro": f1m}

def write_summary(summary: dict) -> None:
    with open("results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    rows = []
    for name, d in summary["models"].items():
        rows.append({"model": name, **d})
    pd.DataFrame(rows).to_csv("results_summary.csv", index=False)
    log("Wrote results_summary.json / results_summary.csv")

def print_final(summary: dict) -> None:
    banner("FINAL SUMMARY")
    hdr = f"{'model':16s} {'acc':>8s} {'F1m':>8s} {'params':>8s} {'KB':>7s}"
    log(hdr); log("-" * len(hdr))
    for name, d in summary["models"].items():
        log(f"{name:16s} {d['acc']*100:7.2f}% {d['f1_macro']*100:7.2f}% "
            f"{d.get('params','-'):>8} {d.get('kb','-'):>7}")
    log("-" * len(hdr))
    t = summary["targets"]
    ok = t["acc_ok"] and t["params_ok"] and t["memory_ok"] and t["flash_ok"]
    log(f"TARGETS: acc>=90% {'OK' if t['acc_ok'] else 'FAIL'} | "
        f"params<=10000 {'OK' if t['params_ok'] else 'FAIL'} | "
        f"mem<=9.8KB {'OK' if t['memory_ok'] else 'FAIL'} | "
        f"flash<=128KB {'OK' if t['flash_ok'] else 'FAIL'}")
    log(f"ALL TARGETS: {'PASS' if ok else 'CHECK NEEDED'}")

def main():
    global _log_fh
    ap = argparse.ArgumentParser(description="MCML LAB2 - IoT IDS pipeline")
    ap.add_argument("--data", default=RunConfig.data)
    ap.add_argument("--team", default="TEAM")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--epochs-qat", type=int, default=None)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--search-trials", type=int, default=8)
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--no-class-weight", action="store_true")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--scaler", default="minmax",
                    choices=["minmax", "maxabs", "standard", "robust",
                             "quantile", "l1", "l2", "max"],
                    help="feature scaling; minmax is best for int8 deployment")
    ap.add_argument("--imbalance", default="none",
                    choices=["none", "random", "smote", "svm", "kmeans", "adasyn"],
                    help="oversampling method for class imbalance (train only)")
    ap.add_argument("--features", default="none",
                    choices=["none", "pca", "lda", "variance", "rfe", "sfs", "importance"],
                    help="feature engineering / selection method")
    ap.add_argument("--feat-components", type=int, default=32,
                    help="components for pca/lda")
    ap.add_argument("--l2", type=float, default=0.0, help="L2 weight decay lambda")
    ap.add_argument("--lr-schedule", default="plateau", choices=["plateau", "step", "none"])
    ap.add_argument("--quant", default="qat", choices=["qat", "ptq", "both"],
                    help="quantization strategy")
    args = ap.parse_args()

    cfg = RunConfig(data=args.data, team=args.team, batch=args.batch,
                    do_search=args.search, search_trials=args.search_trials,
                    scaler=args.scaler, imbalance=args.imbalance,
                    features=args.features, feat_components=args.feat_components,
                    l2=args.l2, lr_schedule=args.lr_schedule, quant=args.quant)
    if args.epochs is not None:
        cfg.epochs_float = args.epochs
    if args.epochs_qat is not None:
        cfg.epochs_qat = args.epochs_qat
    cfg.use_class_weight = not args.no_class_weight
    if not args.no_baseline:
        cfg.fast = args.fast
    cfg.apply_fast()

    _log_fh = open(LOG_PATH, "w", encoding="utf-8")
    t0 = time.time()
    set_seed()

    banner("MCML LAB2 - IoT INTRUSION DETECTION (CICIoT2023-1M)")
    log(f"Python {platform.python_version()} | TF {tf.__version__} | "
        f"GPU {tf.config.list_physical_devices('GPU')}")
    log(f"Config: {json.dumps({k: v for k, v in asdict(cfg).items() if k != 'data'}, ensure_ascii=False)}")

    df = load_data(cfg.data)
    dataset_audit(df)
    data = preprocess(df, cfg.val_size, cfg.test_size, cfg.scaler)
    data = balance_training_set(data, cfg.imbalance)
    data = feature_transform(data, cfg.features, cfg.feat_components)

    summary = {"config": asdict(cfg), "models": {}}

    if not args.no_baseline:
        bl = run_baselines(data, cfg.baseline_sample)
        for k, v in bl.items():
            summary["models"][k] = {"acc": v["acc"], "f1_macro": v["f1_macro"]}

    arch = architecture_search(data, cfg) if cfg.do_search else \
        {"hidden": DEFAULT_HIDDEN, "dropout": DEFAULT_DROPOUT, "lr": 1e-3}
    summary["arch"] = {"hidden": list(arch["hidden"]), "dropout": arch["dropout"], "lr": arch["lr"]}

    base_model, _, n_params = train_float(data, cfg, arch)
    base_model.save("mlp_float.keras")
    log("Saved mlp_float.keras")

    float_eval = evaluate(base_model, data, "Float MLP", "float", "report_float.txt")
    plot_roc_pr(float_eval["probs"], data["yi_te"], data["class_names"], "float", "Float MLP")
    summary["models"]["Float MLP"] = {"acc": float_eval["acc"], "f1_macro": float_eval["f1_macro"],
                                      "params": n_params, "kb": round(model_memory_kb(n_params), 2)}

    tflite_path = f"model_int_{cfg.team}.tflite"

    if cfg.quant == "ptq":
        size_kb = export_ptq(base_model, data, tflite_path)
        tfl_eval = verify_tflite(tflite_path, data)
        summary["models"]["TFLite int8 (PTQ)"] = {
            "acc": tfl_eval["acc"], "f1_macro": tfl_eval["f1_macro"],
            "params": n_params, "kb": round(size_kb, 2)}
    else:
        qat_model, _, nontrainable = train_qat(data, cfg, base_model, arch)
        qat_model.save("mlp_qat.h5")
        log("Saved mlp_qat.h5")
        qat_eval = evaluate(qat_model, data, "QAT MLP", "qat", "report_qat.txt")
        plot_roc_pr(qat_eval["probs"], data["yi_te"], data["class_names"], "qat", "QAT MLP")
        summary["models"]["QAT MLP"] = {"acc": qat_eval["acc"], "f1_macro": qat_eval["f1_macro"],
                                        "params": n_params, "non_trainable": nontrainable}

        size_kb = export_tflite(qat_model, data, tflite_path)
        tfl_eval = verify_tflite(tflite_path, data)
        summary["models"]["TFLite int8"] = {
            "acc": tfl_eval["acc"], "f1_macro": tfl_eval["f1_macro"],
            "params": n_params, "kb": round(size_kb, 2)}

        if cfg.quant == "both":
            ptq_path = f"model_int_{cfg.team}_ptq.tflite"
            ptq_kb = export_ptq(base_model, data, ptq_path)
            ptq_eval = verify_tflite(ptq_path, data)
            summary["models"]["TFLite int8 (PTQ)"] = {
                "acc": ptq_eval["acc"], "f1_macro": ptq_eval["f1_macro"],
                "params": n_params, "kb": round(ptq_kb, 2)}

    summary["targets"] = {
        "acc_ok": bool(tfl_eval["acc"] >= MIN_ACCURACY),
        "params_ok": bool(n_params <= PARAM_BUDGET),
        "memory_ok": bool(model_memory_kb(n_params) <= MEM_BUDGET_KB + 0.05),
        "flash_ok": bool(size_kb <= FLASH_BUDGET_KB),
    }
    summary["elapsed_sec"] = round(time.time() - t0, 1)

    print_final(summary)
    write_summary(summary)
    log(f"Total elapsed: {summary['elapsed_sec']}s")
    log(f"Log: {LOG_PATH}")

    _log_fh.close()

if __name__ == "__main__":
    main()
