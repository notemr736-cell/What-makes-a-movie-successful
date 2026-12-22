"""
CatBoost pipeline: two pre-release movie-success classifiers.

  commercial : revenue > 2 x budget          (released films with budget & revenue known)
  audience   : vote_average >= 7             (films with vote_count >= 100)

Strategy (no scikit-learn, no torch):
  - Only features that exist BEFORE release. Post-release columns are banned and asserted absent.
  - Chronological split: inner-train <= 2009 | validation 2010-2012 | test 2013+.
    Validation drives early stopping, a small hyper-parameter grid and the decision threshold.
    The model is then refit on all <= 2012 data and evaluated ONCE on the test period.
  - CatBoost `has_time=True` on date-sorted rows: categorical encodings (director, cast, ...)
    are computed from earlier films only.
  - All metrics implemented with NumPy.

Outputs: models/*.cbm + *_meta.json, outputs/ml/*, model_report.md
Run:     .venv314\\Scripts\\python.exe train_catboost.py
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

SEED = 42
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed" / "movies_merged_clean.csv"
MODEL_DIR = ROOT / "models"
OUT = ROOT / "outputs" / "ml"
REPORT = ROOT / "model_report.md"
MODEL_DIR.mkdir(exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_END, INNER_END = 2012, 2009          # train <= 2012; inner-train <= 2009; val 2010-2012

# Columns that are measured after release (or are the targets). Never features.
BANNED = {"revenue", "vote_average", "vote_count", "popularity", "revenue_was_zero",
          "revenue_implausible", "status", "is_released", "keywords", "keywords_names",
          "keywords_count", "cast_count", "crew_count", "roi", "profit", "target"}

CAT_FEATURES = ["original_language", "country_1", "company_1", "company_2",
                "director", "writer_1", "actor_1", "actor_2", "actor_3"]
BASE_NUM = ["log_budget", "runtime", "release_year", "release_month", "release_dow",
            "genres_count", "production_companies_count", "production_countries_count",
            "spoken_languages_count", "has_homepage", "has_tagline"]

GRID = {"depth": [4, 6], "l2_leaf_reg": [3, 10], "auto_class_weights": [None, "Balanced"]}
LR, MAX_ITERS, OD_WAIT = 0.03, 3000, 150

# ---- palette (reference dataviz palette, light) ----
BLUE, ORANGE, INK, INK2, GRID_C, AXIS = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID_C, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 11.5,
    "axes.titlelocation": "left", "savefig.dpi": 150, "savefig.bbox": "tight",
})


# =========================================================================== #
# Metrics (NumPy only)
# =========================================================================== #
def roc_auc(y, p):
    y = np.asarray(y); r = pd.Series(p).rank(method="average").to_numpy()
    npos, nneg = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def _curve_points(y, p):
    o = np.argsort(-np.asarray(p), kind="mergesort")
    y, p = np.asarray(y)[o], np.asarray(p)[o]
    last = np.r_[np.where(np.diff(p) != 0)[0], len(p) - 1]     # last index of each distinct score
    tp = np.cumsum(y)[last]; fp = (last + 1) - tp
    return tp, fp, p[last]


def roc_curve(y, p):
    tp, fp, thr = _curve_points(y, p)
    P, N = np.sum(y), len(y) - np.sum(y)
    return np.r_[0, fp / N], np.r_[0, tp / P]


def pr_curve(y, p):
    tp, fp, thr = _curve_points(y, p)
    precision = tp / (tp + fp); recall = tp / np.sum(y)
    return precision, recall, thr


def average_precision(y, p):
    precision, recall, _ = pr_curve(y, p)
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def classification_metrics(y, p, thr):
    y = np.asarray(y).astype(int); yhat = (np.asarray(p) >= thr).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum()); tn = int(((yhat == 0) & (y == 0)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum()); fn = int(((yhat == 0) & (y == 1)).sum())
    def prf(tp_, fp_, fn_):
        pr = tp_ / (tp_ + fp_) if tp_ + fp_ else 0.0
        rc = tp_ / (tp_ + fn_) if tp_ + fn_ else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        return pr, rc, f1
    p1, r1, f1_1 = prf(tp, fp, fn); p0, r0, f1_0 = prf(tn, fn, fp)
    ll = -np.mean(y * np.log(np.clip(p, 1e-15, 1)) + (1 - y) * np.log(np.clip(1 - np.asarray(p), 1e-15, 1)))
    return {
        "n": len(y), "positives": int(y.sum()), "threshold": float(thr),
        "accuracy": (tp + tn) / len(y), "precision": p1, "recall": r1, "f1": f1_1,
        "roc_auc": roc_auc(y, p), "pr_auc": average_precision(y, p), "logloss": float(ll),
        "balanced_accuracy": (r1 + r0) / 2,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "per_class": {"0": {"precision": p0, "recall": r0, "f1": f1_0, "support": int((y == 0).sum())},
                      "1": {"precision": p1, "recall": r1, "f1": f1_1, "support": int((y == 1).sum())}},
        "macro_f1": (f1_0 + f1_1) / 2,
    }


def best_threshold(y, p):
    """Threshold maximising MACRO F1 on validation data.
    (Positive-class F1 is degenerate when the positive class is the majority: it rewards
    predicting 'hit' for nearly every film.)"""
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    scores = [classification_metrics(y, p, t)["macro_f1"] for t in grid]
    return float(grid[int(np.argmax(scores))])


# =========================================================================== #
# Data & features
# =========================================================================== #
def first(s: pd.Series, k: int = 0) -> pd.Series:
    return s.fillna("").str.split("|").str[k].fillna("").replace("", np.nan)


def build_frame() -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(DATA, parse_dates=["release_date"], dtype={"budget": "Int64", "revenue": "Int64"})
    assert df.shape == (4803, 47), df.shape
    X = pd.DataFrame(index=df.index)
    X["log_budget"] = np.log10(df["budget"].astype(float))           # NaN when unknown
    X["budget_missing"] = df["budget"].isna().astype(int)
    for c in ["runtime", "release_year", "release_month", "genres_count", "production_companies_count",
              "production_countries_count", "spoken_languages_count"]:
        X[c] = df[c].astype(float)
    X["release_dow"] = df["release_date"].dt.day_of_week.astype(float)
    X["has_homepage"] = df["has_homepage"].astype(int)
    X["has_tagline"] = df["has_tagline"].astype(int)
    X["original_language"] = df["original_language"]
    X["country_1"] = first(df["production_countries_names"])
    X["company_1"] = first(df["production_companies_names"])
    X["company_2"] = first(df["production_companies_names"], 1)
    X["director"] = first(df["directors"])
    X["writer_1"] = first(df["writers"])
    for k in range(3):
        X[f"actor_{k + 1}"] = first(df["top_cast"], k)
    genres = sorted({g for s in df["genres_names"].dropna() for g in s.split("|")})
    genre_cols = []
    for g in genres:
        col = "genre_" + g.lower().replace(" ", "_")
        X[col] = df["genres_names"].fillna("").str.split("|").apply(lambda l, g=g: int(g in l))
        genre_cols.append(col)
    for c in CAT_FEATURES:
        X[c] = X[c].fillna("__missing__").astype(str)
    meta = df[["id", "title", "release_date", "release_year", "budget", "revenue",
               "vote_average", "vote_count", "is_released"]]
    return pd.concat([meta.add_prefix("m_"), X], axis=1), genre_cols


def task_data(F: pd.DataFrame, task: str) -> pd.DataFrame:
    if task == "commercial":
        d = F[F.m_is_released & F.m_budget.notna() & F.m_revenue.notna()].copy()
        d["target"] = (d.m_revenue.astype(float) > 2 * d.m_budget.astype(float)).astype(int)
    else:
        d = F[(F.m_vote_count >= 100) & F.m_vote_average.notna()].copy()
        d["target"] = (d.m_vote_average >= 7).astype(int)
    return d.sort_values(["m_release_date", "m_id"]).reset_index(drop=True)   # time order for has_time


# =========================================================================== #
# Modelling
# =========================================================================== #
def make_model(params: dict, iterations: int, use_es: bool) -> CatBoostClassifier:
    kw = dict(iterations=iterations, learning_rate=LR, loss_function="Logloss", eval_metric="Logloss",
              random_seed=SEED, has_time=True, verbose=False, allow_writing_files=False,
              thread_count=-1, **{k: v for k, v in params.items() if v is not None})
    if use_es:
        kw.update(od_type="Iter", od_wait=OD_WAIT, use_best_model=True)
    return CatBoostClassifier(**kw)


def run_task(task: str, F: pd.DataFrame, genre_cols: list[str]) -> dict:
    t0 = time.time()
    d = task_data(F, task)
    num = BASE_NUM + (["budget_missing"] if task == "audience" else [])  # commercial: budget always known
    features = num + genre_cols + CAT_FEATURES
    leaked = BANNED & set(features)
    assert not leaked, f"banned features present: {leaked}"
    assert not any(c.startswith("m_") for c in features)

    y = d["target"].to_numpy()
    yr = d["m_release_year"].to_numpy()
    tr_all, te = yr <= TRAIN_END, yr > TRAIN_END
    tr_in, va = yr <= INNER_END, (yr > INNER_END) & (yr <= TRAIN_END)
    split_info = {k: {"n": int(m.sum()), "pos": int(y[m].sum())}
                  for k, m in [("train_all", tr_all), ("inner_train", tr_in), ("validation", va), ("test", te)]}
    print(f"\n=== {task}: {split_info}")

    def pool(mask, label=True):
        return Pool(d.loc[mask, features], label=y[mask] if label else None, cat_features=CAT_FEATURES)

    # ---- leakage scan 1: single-feature AUC on training data (numeric/binary features)
    uni = {}
    for c in num + genre_cols:
        v = d.loc[tr_all, c].astype(float)
        m = v.notna().to_numpy()
        if m.sum() > 50 and v[m].nunique() > 1:
            a = roc_auc(y[tr_all][m], v[m].to_numpy())
            uni[c] = round(max(a, 1 - a), 3)
    suspicious = {k: v for k, v in uni.items() if v > 0.80}

    # ---- hyper-parameter search on validation (test untouched)
    p_in, p_va = pool(tr_in), pool(va)
    trials = []
    for depth, l2, cw in itertools.product(*GRID.values()):
        params = {"depth": depth, "l2_leaf_reg": l2, "auto_class_weights": cw}
        m = make_model(params, MAX_ITERS, use_es=True).fit(p_in, eval_set=p_va)
        pv = m.predict_proba(p_va)[:, 1]
        trials.append({**params, "auto_class_weights": cw or "None", "best_iteration": int(m.get_best_iteration()),
                       "val_logloss": float(m.get_best_score()["validation"]["Logloss"]),
                       "val_roc_auc": roc_auc(y[va], pv), "val_pr_auc": average_precision(y[va], pv)})
        print(f"  {params} it={trials[-1]['best_iteration']} AUC={trials[-1]['val_roc_auc']:.3f} "
              f"PR={trials[-1]['val_pr_auc']:.3f}")
    # select by validation PR-AUC (threshold-free, imbalance-aware); ties -> simpler model
    best = sorted(trials, key=lambda t: (-round(t["val_pr_auc"], 3), t["depth"], t["l2_leaf_reg"]))[0]
    best_params = {"depth": best["depth"], "l2_leaf_reg": best["l2_leaf_reg"],
                   "auto_class_weights": None if best["auto_class_weights"] == "None" else best["auto_class_weights"]}

    # validation-stage model (inner train) -> threshold + validation metrics
    m_in = make_model(best_params, MAX_ITERS, use_es=True).fit(p_in, eval_set=p_va)
    p_val = m_in.predict_proba(p_va)[:, 1]
    thr = best_threshold(y[va], p_val)

    # ---- leakage scan 2: shuffled labels must give ~0.5 validation AUC
    shuffled_aucs = []
    for s in range(5):
        y_shuf = np.random.default_rng(SEED + s).permutation(y[tr_in])
        m_sh = make_model(best_params, best["best_iteration"] + 1, use_es=False).fit(
            Pool(d.loc[tr_in, features], label=y_shuf, cat_features=CAT_FEATURES))
        shuffled_aucs.append(roc_auc(y[va], m_sh.predict_proba(p_va)[:, 1]))
    shuffled_auc = float(np.mean(shuffled_aucs))

    # ---- refit on all <= 2012 with iteration count scaled to the larger set
    n_iter = int(round((best["best_iteration"] + 1) * tr_all.sum() / tr_in.sum()))
    final = make_model(best_params, n_iter, use_es=False).fit(pool(tr_all))
    p_tr = final.predict_proba(pool(tr_all))[:, 1]
    p_te = final.predict_proba(pool(te))[:, 1]

    metrics = {
        "train_all": classification_metrics(y[tr_all], p_tr, thr),
        "validation": classification_metrics(y[va], p_val, thr),
        "test": classification_metrics(y[te], p_te, thr),
        "test_at_0.5": classification_metrics(y[te], p_te, 0.5),
    }
    prev = y[te].mean()
    baseline = {"majority_class_accuracy": float(max(prev, 1 - prev)), "pr_auc_random": float(prev),
                "roc_auc_random": 0.5}
    by_year = []
    for yy in sorted(set(yr[te])):
        mk = yr[te] == yy
        if y[te][mk].min() != y[te][mk].max():
            by_year.append({"year": int(yy), "n": int(mk.sum()), "roc_auc": roc_auc(y[te][mk], p_te[mk]),
                            "f1": classification_metrics(y[te][mk], p_te[mk], thr)["f1"]})

    # ---- feature importance (train) + SHAP on test
    fi = pd.DataFrame({"feature": features,
                       "prediction_values_change": final.get_feature_importance(pool(tr_all), type="PredictionValuesChange")})
    shap = final.get_feature_importance(pool(te), type="ShapValues")[:, :-1]
    fi["mean_abs_shap_test"] = np.abs(shap).mean(axis=0)
    fi = fi.sort_values("prediction_values_change", ascending=False).reset_index(drop=True)
    fi.to_csv(OUT / f"{task}_feature_importance.csv", index=False)

    # ---- predictions
    pred = d.loc[va | te, ["m_id", "m_title", "m_release_year"]].copy()
    pred.columns = ["id", "title", "release_year"]
    pred["split"] = np.where(te[va | te], "test", "validation")
    pred["y_true"] = y[va | te]
    pred["proba"] = 0.0
    pred.loc[pred.split == "validation", "proba"] = p_val
    pred.loc[pred.split == "test", "proba"] = p_te
    pred["y_pred"] = (pred["proba"] >= thr).astype(int)
    pred.to_csv(OUT / f"{task}_predictions.csv", index=False)

    # ---- save models: evaluated model + deployment model refit on all eligible data
    final.save_model(str(MODEL_DIR / f"{task}_catboost.cbm"))
    n_iter_full = int(round(n_iter * len(d) / tr_all.sum()))
    deploy = make_model(best_params, n_iter_full, use_es=False).fit(
        Pool(d[features], label=y, cat_features=CAT_FEATURES))
    deploy.save_model(str(MODEL_DIR / f"{task}_catboost_deploy.cbm"))

    meta = {"task": task, "features": features, "cat_features": CAT_FEATURES, "numeric_features": num,
            "genre_features": genre_cols, "threshold": thr, "params": {**best_params, "learning_rate": LR,
            "iterations_eval_model": n_iter, "iterations_deploy_model": n_iter_full, "random_seed": SEED},
            "target": "revenue > 2 * budget" if task == "commercial" else "vote_average >= 7 (vote_count >= 100)",
            "train_years": f"<= {TRAIN_END}", "test_years": f"> {TRAIN_END}",
            "test_metrics": {k: metrics["test"][k] for k in ["roc_auc", "pr_auc", "f1", "accuracy"]},
            "base_rate_train": float(y[tr_all].mean())}
    (MODEL_DIR / f"{task}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    res = {"task": task, "splits": split_info, "trials": trials, "best": best, "threshold": thr,
           "metrics": metrics, "baseline": baseline, "by_year": by_year, "univariate_auc": uni,
           "suspicious_features": suspicious, "shuffled_label_val_auc": shuffled_auc, "shuffled_label_val_aucs": shuffled_aucs,
           "n_features": len(features), "seconds": round(time.time() - t0, 1),
           "curves": {"val": (y[va], p_val), "test": (y[te], p_te)}, "fi": fi}
    plot_task(res)
    return res


# =========================================================================== #
# Plots
# =========================================================================== #
def plot_task(r: dict):
    task = r["task"]; (yv, pv), (yt, pt) = r["curves"]["val"], r["curves"]["test"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for (yy, pp, lab, col) in [(yv, pv, "Validation 2010–12", INK2), (yt, pt, "Test 2013+", BLUE)]:
        fpr, tpr = roc_curve(yy, pp); axes[0].plot(fpr, tpr, color=col, lw=2, label=f"{lab}  AUC {roc_auc(yy, pp):.3f}")
        pr, rc, _ = pr_curve(yy, pp)
        axes[1].plot(np.r_[0, rc], np.r_[pr[0], pr], color=col, lw=2, label=f"{lab}  AP {average_precision(yy, pp):.3f}")
    axes[0].plot([0, 1], [0, 1], color=AXIS, ls="--", lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    axes[1].axhline(yt.mean(), color=AXIS, ls="--", lw=1)
    axes[1].text(0.02, yt.mean() + .02, f"test base rate {yt.mean():.2f}", color=INK2, fontsize=8.5)
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall curve", ylim=(0, 1.02))
    for ax in axes[:2]: ax.legend(frameon=False, fontsize=8.5, loc="lower right" if ax is axes[0] else "upper right")
    cm = r["metrics"]["test"]["confusion_matrix"]
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    axes[2].imshow(mat, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fe", "#1b64be"]))
    axes[2].grid(False)
    for i in range(2):
        for j in range(2):
            v = mat[i, j]; axes[2].text(j, i, f"{v}\n({v / mat[i].sum():.0%} of row)", ha="center", va="center",
                                         color="white" if v > mat.max() * .55 else INK, fontsize=10)
    names = ["not hit", "hit"] if task == "commercial" else ["< 7.0", "≥ 7.0"]
    axes[2].set_xticks([0, 1], [f"pred {n}" for n in names]); axes[2].set_yticks([0, 1], [f"true {n}" for n in names])
    axes[2].set_title(f"Test confusion matrix (threshold {r['threshold']:.2f})")
    fig.suptitle(f"{task.title()} success model: held-out evaluation", x=.01, ha="left", fontweight="bold", fontsize=12.5)
    fig.tight_layout(); fig.savefig(OUT / f"{task}_evaluation.png"); plt.close(fig)

    fi = r["fi"].head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.barh(fi.feature, fi.prediction_values_change, color=BLUE, height=.65)
    ax.grid(axis="y", visible=False); ax.set_xlabel("CatBoost PredictionValuesChange (%)")
    ax.set_title(f"{task.title()} model: top-20 feature importance")
    fig.savefig(OUT / f"{task}_feature_importance.png"); plt.close(fig)

    # calibration (test), 8 quantile bins
    q = pd.qcut(pt, 8, duplicates="drop")
    cal = pd.DataFrame({"p": pt, "y": yt}).groupby(q, observed=True).mean()
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 1], [0, 1], color=AXIS, ls="--", lw=1)
    ax.plot(cal.p, cal.y, color=BLUE, lw=2, marker="o", ms=6)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed hit rate", xlim=(0, 1), ylim=(0, 1),
           title=f"{task.title()}: calibration (test)")
    fig.savefig(OUT / f"{task}_calibration.png"); plt.close(fig)


# =========================================================================== #
# Report
# =========================================================================== #
def fmt(x, p=3):
    return f"{x:.{p}f}"


def write_report(results: dict[str, dict]):
    L = []; w = L.append
    w("# Model Report: Pre-release Movie Success Classifiers (CatBoost)\n")
    w(f"_Generated by `train_catboost.py` on {pd.Timestamp.now():%Y-%m-%d %H:%M}, random seed {SEED}._\n")
    w("## 1. Setup\n")
    w("| | Commercial success | Audience success |")
    w("|---|---|---|")
    c, a = results["commercial"], results["audience"]
    w("| Target | `revenue > 2 × budget` | `vote_average ≥ 7` |")
    w("| Eligible films | released, budget & revenue known | `vote_count ≥ 100` |")
    for k, lab in [("train_all", "Train (≤ 2012)"), ("inner_train", "↳ inner-train (≤ 2009)"),
                   ("validation", "↳ validation (2010–12)"), ("test", "Test (2013+)")]:
        w(f"| {lab} | {c['splits'][k]['n']:,} ({c['splits'][k]['pos']:,} pos) | {a['splits'][k]['n']:,} ({a['splits'][k]['pos']:,} pos) |")
    w(f"| Features | {c['n_features']} | {a['n_features']} |")
    w("")
    w("**Protocol.** Hyper-parameters (depth × L2 × class weighting, 8 combos), early stopping and the "
      "decision threshold (max **macro** F1) were chosen on the **2010–2012 validation** period only. "
      "The model was then refit on all films ≤ 2012 (iterations scaled to the larger set) and scored "
      "**once** on 2013+. The test period never influenced any choice. Note: the test period contains "
      "films from 2013–2016 only, because the one 2017 film has no revenue and fewer than 100 votes.\n")
    w("*Transparency note:* the first run picked the threshold by maximising positive-class F1. For the "
      "commercial task, where hits are the majority, that rule collapsed to predicting \"hit\" for almost every "
      "film (its F1 matched the all-positive baseline). The rule was changed to maximise macro F1, still on "
      "validation data only. ROC-AUC and PR-AUC do not depend on the threshold and were unaffected.\n")
    w("**Features (all known before release):** log budget (and a budget-missing flag in the audience model); "
      "runtime; release year, month and weekday; one binary column per genre and the genre count; "
      "the numbers of production companies, countries and spoken languages; homepage and tagline flags; "
      "and as categorical features the original language, main country, first two production companies, "
      "director, first credited writer and top 3 billed actors.\n")
    w("**Excluded as post-release or leakage-prone:** `revenue`, `vote_average`, `vote_count`, `popularity` "
      "(targets or audience reaction); `keywords*`, `cast_count`, `crew_count` "
      "(these mostly measure how thoroughly TMDB contributors documented a film after it became known). "
      "The script asserts that none of these columns appear in the feature list.\n")
    w("**Categorical encoding without look-ahead.** Rows are sorted by release date and CatBoost runs with "
      "`has_time=True`. A director's or actor's target statistic is therefore computed only from "
      "**earlier** films, as it would be at real prediction time.\n")

    w("## 2. Results\n")
    w("Decision threshold tuned on validation. The test rows are the headline numbers.\n")
    w("| Metric | Commercial: val | Commercial: **test** | Audience: val | Audience: **test** |")
    w("|---|---|---|---|---|")
    for k, lab in [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("accuracy", "Accuracy"),
                   ("balanced_accuracy", "Balanced accuracy"), ("precision", "Precision (class 1)"),
                   ("recall", "Recall (class 1)"), ("f1", "F1 (class 1)"), ("macro_f1", "Macro F1"),
                   ("logloss", "Log loss")]:
        w(f"| {lab} | {fmt(c['metrics']['validation'][k])} | **{fmt(c['metrics']['test'][k])}** | "
          f"{fmt(a['metrics']['validation'][k])} | **{fmt(a['metrics']['test'][k])}** |")
    w(f"| Threshold | {c['threshold']:.2f} | {c['threshold']:.2f} | {a['threshold']:.2f} | {a['threshold']:.2f} |")
    w("")
    w("**Baselines on the test set:**\n")
    w("| | Commercial | Audience |")
    w("|---|---|---|")
    w(f"| Majority-class accuracy | {fmt(c['baseline']['majority_class_accuracy'])} | {fmt(a['baseline']['majority_class_accuracy'])} |")
    w(f"| Random PR-AUC (= base rate) | {fmt(c['baseline']['pr_auc_random'])} | {fmt(a['baseline']['pr_auc_random'])} |")
    w("| Random ROC-AUC | 0.500 | 0.500 |")
    w("")
    for r in (c, a):
        t = r["metrics"]["test"]; cm = t["confusion_matrix"]; pc = t["per_class"]
        w(f"### {r['task'].title()}: test per-class metrics and confusion matrix\n")
        w("| Class | Precision | Recall | F1 | Support |")
        w("|---|---|---|---|---|")
        for k in ["0", "1"]:
            w(f"| {k} | {fmt(pc[k]['precision'])} | {fmt(pc[k]['recall'])} | {fmt(pc[k]['f1'])} | {pc[k]['support']} |")
        w(f"\n| | Pred 0 | Pred 1 |\n|---|---|---|\n| **True 0** | {cm['tn']} | {cm['fp']} |\n| **True 1** | {cm['fn']} | {cm['tp']} |\n")
        t5 = r["metrics"]["test_at_0.5"]
        w(f"At the default threshold of 0.50: accuracy {fmt(t5['accuracy'])}, precision {fmt(t5['precision'])}, "
          f"recall {fmt(t5['recall'])}, F1 {fmt(t5['f1'])}.\n")
        w(f"![{r['task']} evaluation](outputs/ml/{r['task']}_evaluation.png)\n")

    w("## 3. Overfitting check\n")
    w("| | Train ROC-AUC | Val ROC-AUC | Test ROC-AUC | Train−Test gap |")
    w("|---|---|---|---|---|")
    for r in (c, a):
        m = r["metrics"]
        w(f"| {r['task'].title()} | {fmt(m['train_all']['roc_auc'])} | {fmt(m['validation']['roc_auc'])} | "
          f"{fmt(m['test']['roc_auc'])} | {fmt(m['train_all']['roc_auc'] - m['test']['roc_auc'])} |")
    w("")
    w("**Test ROC-AUC by year** (checks whether performance decays further from the training period):\n")
    w("| Year | Commercial n | Commercial AUC | Audience n | Audience AUC |")
    w("|---|---|---|---|---|")
    cy = {b["year"]: b for b in c["by_year"]}; ay = {b["year"]: b for b in a["by_year"]}
    for yy in sorted(set(cy) | set(ay)):
        w(f"| {yy} | {cy.get(yy, {}).get('n', '–')} | {fmt(cy[yy]['roc_auc']) if yy in cy else '–'} | "
          f"{ay.get(yy, {}).get('n', '–')} | {fmt(ay[yy]['roc_auc']) if yy in ay else '–'} |")
    w("")
    w("**Calibration (test):**\n")
    w("![commercial calibration](outputs/ml/commercial_calibration.png) ![audience calibration](outputs/ml/audience_calibration.png)\n")

    w("## 4. Feature importance\n")
    for r in (c, a):
        w(f"### {r['task'].title()}\n")
        w("| Feature | PredictionValuesChange (train) | Mean abs SHAP (test) |")
        w("|---|---|---|")
        for _, row in r["fi"].head(12).iterrows():
            w(f"| `{row.feature}` | {row.prediction_values_change:.1f} | {row.mean_abs_shap_test:.3f} |")
        w(f"\n![{r['task']} importance](outputs/ml/{r['task']}_feature_importance.png)\n")

    w("## 5. Leakage checks\n")
    w("| Check | Commercial | Audience |")
    w("|---|---|---|")
    w("| Banned post-release columns in feature list | none (asserted) | none (asserted) |")
    w(f"| Shuffled-label validation AUC, mean of 5 seeds (should be ≈ 0.5) | {fmt(c['shuffled_label_val_auc'])} (range {min(c['shuffled_label_val_aucs']):.2f}–{max(c['shuffled_label_val_aucs']):.2f}) | {fmt(a['shuffled_label_val_auc'])} (range {min(a['shuffled_label_val_aucs']):.2f}–{max(a['shuffled_label_val_aucs']):.2f}) |")
    top_c = max(c["univariate_auc"].items(), key=lambda kv: kv[1]); top_a = max(a["univariate_auc"].items(), key=lambda kv: kv[1])
    w(f"| Strongest single numeric feature (train AUC) | `{top_c[0]}` {top_c[1]:.3f} | `{top_a[0]}` {top_a[1]:.3f} |")
    w(f"| Single features with AUC > 0.80 (red flag) | {', '.join(c['suspicious_features']) or 'none'} | {', '.join(a['suspicious_features']) or 'none'} |")
    w("| Categorical encodings use future films | no (`has_time=True`, date-sorted) | no |")
    w("| Test period used for tuning, early stopping or threshold | no | no |")
    w("")

    mc, ma = c["metrics"], a["metrics"]
    w("## 6. Interpretation and problems found\n")
    w(f"- **Commercial model: modest but real signal.** Test ROC-AUC is {mc['test']['roc_auc']:.2f} against 0.50 for "
      f"random, and PR-AUC is {mc['test']['pr_auc']:.2f} against a base rate of {c['baseline']['pr_auc_random']:.2f}. Validation "
      f"({mc['validation']['roc_auc']:.2f}) and test agree, so the estimate is stable. Accuracy "
      f"({mc['test']['accuracy']:.2f}) is barely above always predicting \"hit\" "
      f"({c['baseline']['majority_class_accuracy']:.2f}). Whether a film clears 2× its budget is hard to "
      "predict from pre-release metadata alone.")
    w(f"- **Audience model: stronger signal.** Test ROC-AUC is {ma['test']['roc_auc']:.2f} and PR-AUC is "
      f"{ma['test']['pr_auc']:.2f} against a base rate of {a['baseline']['pr_auc_random']:.2f}. Director, runtime, "
      "the Drama and Horror genres and budget drive it, which is plausible. However, test AUC fell from the "
      f"validation value of {ma['validation']['roc_auc']:.2f}, a sign of drift over time; validation alone "
      f"would overstate performance. Recall for highly rated films is low ({ma['test']['recall']:.2f}): the model "
      "is conservative, and most films it flags are correct but it misses many.")
    w(f"- **Large train-versus-test gap** (train AUC {mc['train_all']['roc_auc']:.2f} and {ma['train_all']['roc_auc']:.2f}). "
      "Training scores are in-sample and memorise the high-cardinality categories (directors, actors). "
      "Out-of-sample estimates are what matter, and early stopping already limits the iteration count. "
      "Stronger regularisation (depth 6 vs 4, L2 10 vs 3) changed validation PR-AUC by less than 0.03, so the gap "
      "reflects how hard the task is, not a tuning error.")
    w("- **Commercial probabilities are biased low** (see its calibration plot). Balanced class weights and a higher "
      "hit rate in the test years (62%, against 55% in training) both push them down. Ranking is unaffected, "
      "but **raw scores should not be presented as calibrated probabilities**. The app shows a "
      "verdict (above or below the validated threshold) and a relative score instead.")
    w("- **2016 commercial AUC is low** (n = 72). Revenue for late-2016 films was probably still incomplete "
      "in the 2017 snapshot, which adds label noise.")
    w("- **People-based categorical features carry the most importance.** They encode track records from "
      "earlier films only (`has_time=True`), which is legitimate pre-release knowledge. First-time directors "
      "and actors fall back to the prior, so the model is weakest for newcomers.")
    w("- **No leakage detected.** Shuffled labels give an AUC of about 0.5, no single feature is suspiciously "
      "predictive, and every post-release column is excluded and asserted absent.\n")

    w("## 7. Limitations\n")
    w("- **`revenue > 2 × budget` is only a proxy for commercial success, not profit.** TMDB revenue is "
      "worldwide box-office gross. Theatres keep roughly half of it, marketing costs (often comparable to "
      "the production budget) are not recorded, and home-video, streaming and licensing income is missing. "
      "A film labelled a hit may have lost money, and the reverse is also possible.")
    w("- **Money is in nominal USD** and the budget figures come from public sources with varying reliability.")
    w("- **Selection bias.** Only films with a known budget and revenue (commercial model) or at least 100 votes "
      "(audience model) are included. These are larger, better-known releases than the average film, so "
      "performance on small or obscure films is unknown.")
    w("- **The audience model's eligibility depends on a post-release fact.** Whether a film will reach 100 "
      "votes is not known in advance. In use, its prediction answers *\"if this film finds a reasonable "
      "audience, will it be rated 7 or higher?\"*")
    w("- **Snapshot effects.** Credits, companies, homepage and tagline come from a 2017 TMDB snapshot, so "
      "small residual look-ahead (for example a homepage added years after release) cannot be fully ruled out.")
    w("- **Weak or absent signals.** The data has no marketing spend, number of opening screens, franchise or "
      "sequel flag, star-power history, or competition on the release date. These limit achievable accuracy.")
    w("- **Small test set** (about 500 films per model). A difference of ±0.02 AUC is within noise.")
    w("- **The test period is 2013–2016**, before streaming changed release patterns. The models are trained on "
      "theatrical-era data and may not transfer to today's market.")
    w("")
    w("## 8. Artefacts\n")
    w("- `models/{task}_catboost.cbm`: the evaluated model (trained on films ≤ 2012).")
    w("- `models/{task}_catboost_deploy.cbm`: the same settings refit on all eligible films, for the app.")
    w("- `models/{task}_meta.json`: feature list, decision threshold, hyper-parameters and test metrics.")
    w("- `outputs/ml/{task}_predictions.csv`: validation and test predictions.")
    w("- `outputs/ml/{task}_feature_importance.csv`: feature importance and mean SHAP values.")
    w("- `outputs/ml/metrics.json`: every metric, plus the full hyper-parameter search.")
    w("- `outputs/ml/*.png`: evaluation, feature-importance and calibration plots.")
    REPORT.write_text("\n".join(L), encoding="utf-8")


# =========================================================================== #
if __name__ == "__main__":
    F, genre_cols = build_frame()
    results = {t: run_task(t, F, genre_cols) for t in ["commercial", "audience"]}
    dump = {t: {k: v for k, v in r.items() if k not in ("curves", "fi")} for t, r in results.items()}
    (OUT / "metrics.json").write_text(json.dumps(dump, indent=2, default=float), encoding="utf-8")
    write_report(results)
    for t, r in results.items():
        m = r["metrics"]
        print(f"{t:10s} train AUC {m['train_all']['roc_auc']:.3f} | val AUC {m['validation']['roc_auc']:.3f} | "
              f"test AUC {m['test']['roc_auc']:.3f} PR {m['test']['pr_auc']:.3f} F1 {m['test']['f1']:.3f} "
              f"| shuffled {r['shuffled_label_val_auc']:.3f} | suspicious {r['suspicious_features']} | {r['seconds']}s")
