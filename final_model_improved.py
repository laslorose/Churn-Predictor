"""Final model, improved: final_model.py (Kaggle 0.68999) plus what we learned.

The features, cutoffs and training rows are those of final_model.py (its
functions are imported from it). What changes:

1. Weekday-proof windows. The test cutoff is a Tuesday, so its last 3 days
   are Saturday, Sunday and Monday, the quietest days of the week. The 3-day
   and 1-day windows are dropped; the remaining windows are whole weeks
   (7, 14 and 21 days, and the whole history).
2. Tuesday validation dates, like the test: 2018-10-30 and 2018-11-06.
3. No leak: the cancel chances used for a validation date are estimated only
   from the events before it.
4. Feature selection: we keep the features whose random shuffling lowers the
   validation AUC (permutation importance, mean over the two dates).
5. Hyperparameter search: random search ranked by AUC. The number of trees is
   tuned on the validation dates instead of on a random 10% of the training
   rows (the same user appears in many cutoffs, so a random holdout is almost
   a copy of the training rows). Among the settings within one standard
   error of the best, we take the most regularized one.
6. One model instead of the average of two.
7. The threshold is tuned on the latest validation date, whose model is the
   closest to the final one (version 2 showed that a threshold tuned with
   much less training data does not transfer). It is checked by
   cross-fitting: tuned on one date, scored on the other.

Run it from the project folder (about 30 minutes):

    .venv/bin/python final_model_improved.py

It writes submission_improved.csv and model_improved_curves.png.
"""
import warnings

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from final_model import (CHURN_PAGE, DATA, HORIZON, TEST_CUTOFF, TRAIN_CUTOFFS,
                         cancel_chances, load_events, risk_events_of,
                         risk_features, user_features)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (after choosing the backend)

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)

TUNE_DATES = [pd.Timestamp("2018-10-30"), pd.Timestamp("2018-11-06")]  # Tuesdays
NOT_WHOLE_WEEKS = ("3d_", "trend_3d_", "risk_3d", "risk_1d", "risk_visits_3d_",
                   "risk_visits_1d_")
META = ["y", "returning", "cutoff"]
OLD_SETTING = {"max_leaf_nodes": 15, "min_samples_leaf": 300,
               "l2_regularization": 0.0, "max_features": 1.0}
LEARNING_RATE = 0.05
MAX_TREES = 500
TREE_STEPS = np.arange(25, MAX_TREES + 1, 25)
N_SETTINGS = 20
THRESHOLDS = np.round(np.arange(0.30, 0.701, 0.0125), 4)


# -------------------------------------------------------------- the rows
def labelled_users(events, cutoff, cancel_time):
    """Build the activity and session features of one cutoff, with labels.

    Parameters
    ----------
    events : pandas.DataFrame
        Training log from ``load_events``.
    cutoff : pandas.Timestamp
        The cutoff date.
    cancel_time : pandas.Series
        Time of each user's cancellation.

    Returns
    -------
    pandas.DataFrame
        Users still subscribed at the cutoff, with ``y`` (cancels within
        10 days), ``returning`` (has events within 10 days) and ``cutoff``.
    """
    X = user_features(events, cutoff)
    cancelled = cancel_time.reindex(X.index)
    X = X[cancelled.isna() | (cancelled >= cutoff)].copy()
    X["y"] = (cancel_time.reindex(X.index) < cutoff + HORIZON).astype(int)
    after = events[(events["time"] >= cutoff) & (events["time"] < cutoff + HORIZON)]
    X["returning"] = X.index.isin(set(after["userId"].astype(str))).astype(int)
    X["cutoff"] = cutoff
    return X


def with_risk(base, risk_events, cutoffs, chances):
    """Join the cancel-risk features to the rows of several cutoffs.

    Parameters
    ----------
    base : dict
        Rows of each cutoff from ``labelled_users``, keyed by date text.
    risk_events : pandas.DataFrame
        Training log from ``risk_events_of``.
    cutoffs : list of pandas.Timestamp
        The cutoffs to use.
    chances : pandas.Series
        Output of ``cancel_chances``.

    Returns
    -------
    pandas.DataFrame
        The rows of all these cutoffs, returning users only.
    """
    parts = [base[str(c.date())].join(risk_features(risk_events, c, chances),
                                      how="left") for c in cutoffs]
    rows = pd.concat(parts)
    return rows[rows["returning"] == 1]


# ------------------------------------------------------------- the model
def make_model(params, n_trees):
    """Return a gradient boosting classifier without early stopping.

    Parameters
    ----------
    params : dict
        ``max_leaf_nodes``, ``min_samples_leaf``, ``l2_regularization`` and
        ``max_features``.
    n_trees : int
        Number of trees.

    Returns
    -------
    sklearn.ensemble.HistGradientBoostingClassifier
        The unfitted model.
    """
    return HistGradientBoostingClassifier(
        learning_rate=LEARNING_RATE, max_iter=int(n_trees), early_stopping=False,
        class_weight="balanced", random_state=0, **params)


def auc_per_tree_count(model, X, y):
    """Return the AUC after each number of trees in TREE_STEPS."""
    aucs = []
    for i, proba in enumerate(model.staged_predict_proba(X), start=1):
        if i in TREE_STEPS:
            aucs.append(roc_auc_score(y, proba[:, 1]))
    return np.array(aucs)


def select_features(folds, candidates):
    """Keep the features whose shuffling lowers the validation AUC on average.

    Parameters
    ----------
    folds : list of tuple
        (training rows, validation rows) for each validation date.
    candidates : list of str
        All candidate feature names.

    Returns
    -------
    list of str
        The kept features, most important first.
    """
    per_fold = []
    for train, valid in folds:
        model = make_model(OLD_SETTING, 200).fit(train[candidates], train["y"])
        result = permutation_importance(model, valid[candidates], valid["y"],
                                        scoring="roc_auc", n_repeats=3,
                                        random_state=0)
        per_fold.append(pd.Series(result.importances_mean, index=candidates))
    table = pd.concat(per_fold, axis=1, keys=[str(d.date()) for d in TUNE_DATES])
    table["mean"] = table.mean(axis=1)
    table = table.sort_values("mean", ascending=False)
    print("\npermutation importance (drop in validation AUC):")
    print(table.round(4).to_string(), flush=True)
    return list(table.index[table["mean"] > 0])


def search(folds, features):
    """Random search over the hyperparameters, ranked by mean validation AUC.

    Parameters
    ----------
    folds : list of tuple
        (training rows, validation rows) for each validation date.
    features : list of str
        The selected features.

    Returns
    -------
    pandas.DataFrame
        One row per setting, with its best number of trees and its AUC.
    """
    rng = np.random.default_rng(0)
    settings = [OLD_SETTING]
    for _ in range(N_SETTINGS - 1):
        settings.append({
            "max_leaf_nodes": int(rng.choice([4, 7, 15, 31])),
            "min_samples_leaf": int(round(10 ** rng.uniform(np.log10(30), 3.5))),
            "l2_regularization": float(rng.choice([0.0, 1.0, 10.0])),
            "max_features": float(rng.choice([0.5, 0.75, 1.0])),
        })
    rows = []
    for k, params in enumerate(settings):
        curves = [auc_per_tree_count(make_model(params, MAX_TREES)
                                     .fit(tr[features], tr["y"]),
                                     va[features], va["y"])
                  for tr, va in folds]
        mean = np.mean(curves, axis=0)
        best = int(np.argmax(mean))
        rows.append({**params, "n_trees": int(TREE_STEPS[best]),
                     "auc": mean[best]})
        print(f"setting {k + 1:2d}/{len(settings)} {params} -> "
              f"{TREE_STEPS[best]} trees, AUC {mean[best]:.4f}", flush=True)
    return pd.DataFrame(rows)


def fold_predictions(folds, features, params, n_trees):
    """Return (true labels, predicted probabilities) on each validation date."""
    preds = []
    for tr, va in folds:
        model = make_model(params, n_trees).fit(tr[features], tr["y"])
        preds.append((va["y"].to_numpy(), model.predict_proba(va[features])[:, 1]))
    return preds


def standard_error(preds, n_boot=200):
    """Bootstrap standard error of the mean validation AUC over the dates."""
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(n_boot):
        aucs = []
        for y, p in preds:
            i = rng.integers(0, len(y), len(y))
            aucs.append(roc_auc_score(y[i], p[i]))
        boots.append(np.mean(aucs))
    return float(np.std(boots))


def best_threshold(y, p):
    """Return the threshold with the best balanced accuracy, and that score."""
    scores = [balanced_accuracy_score(y, p > t) for t in THRESHOLDS]
    i = int(np.argmax(scores))
    return float(THRESHOLDS[i]), float(scores[i])


def plot_curves(fold, features, params, n_trees):
    """Plot training and validation AUC against two complexity settings.

    Left: the minimum number of rows per leaf (small = complex trees).
    Right: the number of trees. The gap between the curves shows how much
    the model memorizes its training rows.
    """
    tr, va = fold
    leaves = [10, 30, 100, 300, 1000, 3000]
    tr_auc, va_auc = [], []
    for m in leaves:
        model = make_model({**params, "min_samples_leaf": m}, n_trees)
        model.fit(tr[features], tr["y"])
        tr_auc.append(roc_auc_score(tr["y"], model.predict_proba(tr[features])[:, 1]))
        va_auc.append(roc_auc_score(va["y"], model.predict_proba(va[features])[:, 1]))
    model = make_model(params, MAX_TREES).fit(tr[features], tr["y"])
    tr_trees = auc_per_tree_count(model, tr[features], tr["y"])
    va_trees = auc_per_tree_count(model, va[features], va["y"])

    label = f"validation {TUNE_DATES[-1].date()}"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(leaves, tr_auc, "o-", label="training rows")
    axes[0].plot(leaves, va_auc, "o-", label=label)
    axes[0].axvline(params["min_samples_leaf"], color="grey", ls="--", label="chosen")
    axes[0].set(xscale="log", xlabel="min_samples_leaf (left = more complex)",
                ylabel="AUC", title="Complexity of each tree")
    axes[1].plot(TREE_STEPS, tr_trees, label="training rows")
    axes[1].plot(TREE_STEPS, va_trees, label=label)
    axes[1].axvline(n_trees, color="grey", ls="--", label="chosen")
    axes[1].set(xlabel="number of trees", ylabel="AUC", title="Number of trees")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(DATA / "model_improved_curves.png", dpi=120)


# ------------------------------------------------------------------ main
def main():
    """Select features, tune, check, then train on everything and submit."""
    print("loading the training log ...", flush=True)
    events = load_events("train")
    cancels = events[events["page"] == CHURN_PAGE]
    cancel_time = cancels.groupby(cancels["userId"].astype(str))["time"].min()
    risk_events = risk_events_of(events)

    # activity and session features do not depend on the cancel chances:
    # compute them once per cutoff
    base = {}
    for c in sorted(set(TRAIN_CUTOFFS) | set(TUNE_DATES)):
        base[str(c.date())] = labelled_users(events, c, cancel_time)
        print(f"features of {c.date()} ({c.day_name()}) done", flush=True)

    # one fold per Tuesday: earlier cutoffs only, chances from before it
    folds = []
    for v in TUNE_DATES:
        chances = cancel_chances(risk_events[risk_events["time"] < v])
        cutoffs = [c for c in TRAIN_CUTOFFS if c + HORIZON <= v]
        train = with_risk(base, risk_events, cutoffs, chances)
        valid = with_risk(base, risk_events, [v], chances)
        folds.append((train, valid))
        print(f"fold {v.date()}: {len(cutoffs)} cutoffs, {len(train)} training "
              f"rows, {len(valid)} validation users, {valid['y'].mean():.1%} "
              "cancel", flush=True)
    candidates = [c for c in folds[0][0].columns
                  if c not in META and not c.startswith(NOT_WHOLE_WEEKS)]
    print(f"{len(candidates)} candidate features (whole-week windows only)")

    # 1. features with signal
    features = select_features(folds, candidates)
    print(f"\nkept {len(features)} of {len(candidates)} features", flush=True)

    # 2. hyperparameters: best AUC, then the most regularized within 1 SE
    results = search(folds, features)
    top = results.loc[results["auc"].idxmax()]
    top_params = {"max_leaf_nodes": int(top["max_leaf_nodes"]),
                  "min_samples_leaf": int(top["min_samples_leaf"]),
                  "l2_regularization": float(top["l2_regularization"]),
                  "max_features": float(top["max_features"])}
    se = standard_error(fold_predictions(folds, features, top_params,
                                         top["n_trees"]))
    close = results[results["auc"] >= top["auc"] - se].copy()
    close["neg_leaf"] = -close["min_samples_leaf"]
    close["neg_l2"] = -close["l2_regularization"]
    chosen = close.sort_values(["max_leaf_nodes", "neg_leaf", "neg_l2",
                                "max_features", "n_trees"]).iloc[0]
    params = {"max_leaf_nodes": int(chosen["max_leaf_nodes"]),
              "min_samples_leaf": int(chosen["min_samples_leaf"]),
              "l2_regularization": float(chosen["l2_regularization"]),
              "max_features": float(chosen["max_features"])}
    n_trees = int(chosen["n_trees"])
    print(f"\nbest AUC {top['auc']:.4f} (standard error {se:.4f}); "
          f"{len(close)} settings within one standard error")
    print(f"chosen (most regularized of those): {params}, {n_trees} trees, "
          f"AUC {chosen['auc']:.4f}", flush=True)

    # 3. threshold from the latest date, checked by cross-fitting
    (y1, p1), (y2, p2) = fold_predictions(folds, features, params, n_trees)
    t1, _ = best_threshold(y1, p1)
    threshold, _ = best_threshold(y2, p2)
    print(f"\nthreshold {threshold} (tuned on {TUNE_DATES[1].date()})")
    print("cross-fitted balanced accuracy (threshold tuned on the other date):")
    print(f"  {TUNE_DATES[0].date()}: {balanced_accuracy_score(y1, p1 > threshold):.4f}"
          f"   {TUNE_DATES[1].date()}: {balanced_accuracy_score(y2, p2 > t1):.4f}")
    train, valid = folds[1]
    model = make_model(params, n_trees).fit(train[features], train["y"])
    auc_train = roc_auc_score(train["y"], model.predict_proba(train[features])[:, 1])
    auc_valid = roc_auc_score(valid["y"], model.predict_proba(valid[features])[:, 1])
    print(f"memorization check on {TUNE_DATES[1].date()}: training AUC "
          f"{auc_train:.4f}, validation AUC {auc_valid:.4f}", flush=True)
    plot_curves(folds[1], features, params, n_trees)
    print("wrote model_improved_curves.png", flush=True)

    # 4. final model: all cutoffs, chances from the whole training log
    chances = cancel_chances(risk_events)
    full = with_risk(base, risk_events, TRAIN_CUTOFFS, chances)
    del events, risk_events
    final = make_model(params, n_trees).fit(full[features], full["y"])
    test = load_events("test")
    X_test = user_features(test, TEST_CUTOFF).join(
        risk_features(risk_events_of(test), TEST_CUTOFF, chances), how="left")
    proba = pd.Series(final.predict_proba(X_test[features])[:, 1],
                      index=X_test.index)
    sub = pd.read_csv(DATA / "example_submission.csv")
    churn = sub["id"].astype(str).map(proba).fillna(0) > threshold
    sub["target"] = churn.astype(int)
    sub.to_csv(DATA / "submission_improved.csv", index=False)
    print(f"\nwrote submission_improved.csv: {len(full)} training rows, "
          f"{len(sub)} test users, {sub['target'].mean():.1%} predicted to churn")


if __name__ == "__main__":
    main()
