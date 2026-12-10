"""Churn prediction: our final model (Kaggle 0.68425).

It builds on our previous model (final_model.py, Kaggle 0.68999) and keeps its
features, cutoffs and training rows; this file contains everything and runs on
its own. What changes compared with the previous model:

1. Weekday-proof windows. The test cutoff is a Tuesday, so its last 3 days
   are Saturday, Sunday and Monday, the quietest days of the week. The 3-day
   and 1-day windows are dropped; the remaining windows are whole weeks
   (7, 14 and 21 days, and the whole history).
2. Tuesday validation dates, like the test: 2018-10-30 and 2018-11-06.
3. No leak, the cancel chances used for a validation date are estimated only
   from the events before it.
4. Feature selection: we keep the features whose random shuffling lowers the
   validation AUC (permutation importance, mean over the two dates).
5. Hyperparameter search, random search ranked by AUC. The number of trees is
   tuned on the validation dates instead of on a random 10% of the training
   rows (the same user appears in many cutoffs, so a random holdout is almost
   a copy of the training rows). Among the settings within one standard
   error of the best, we take the most regularized one.
6. One model instead of the average of two.
7. The threshold is tuned on the latest validation date, whose model is the
   closest to the final one (version 2 showed that a threshold tuned with
   much less training data does not transfer). It is checked by
   cross-fitting, tuned on one date, scored on the other.
"""
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (after choosing the backend)

# pandas warns that adding many columns one by one is slow; it is harmless here
warnings.simplefilter("ignore", pd.errors.PerformanceWarning)

# ----------------------------------------------------------------- the data
DATA = Path(__file__).resolve().parent
COLUMNS = ["userId", "page", "time", "registration", "level", "sessionId",
           "length", "gender", "auth", "artist", "itemInSession"]
CHURN_PAGE = "Cancellation Confirmation"
DAY = pd.Timedelta(days=1)
HOUR = pd.Timedelta(hours=1)
HORIZON = 10 * DAY
TEST_CUTOFF = pd.Timestamp("2018-11-20")
# Every 2 days from 2018-10-12, plus 2018-11-10: the last cutoff whose 10-day
# label window still fits in the training log (it ends on 2018-11-20).
TRAIN_CUTOFFS = (list(pd.date_range("2018-10-12", "2018-11-09", freq="2D"))
                 + [pd.Timestamp("2018-11-10")])
TUNE_DATES = [pd.Timestamp("2018-10-30"), pd.Timestamp("2018-11-06")]  # Tuesdays

# activity features (whole-week windows only)
WINDOWS = {"all": None, "14d": 14, "7d": 7}
PAGES = ["NextSong", "Thumbs Up", "Thumbs Down", "Add to Playlist", "Add Friend",
         "Roll Advert", "Downgrade", "Upgrade", "Submit Downgrade", "Submit Upgrade",
         "Help", "Error", "Settings", "Save Settings", "Logout", "Home", "About"]
PER_SONG_PAGES = ["Thumbs Up", "Thumbs Down", "Roll Advert", "Add to Playlist",
                  "Add Friend", "Error", "Help"]
SINCE_PAGES = ["Submit Downgrade", "Submit Upgrade", "Downgrade", "Thumbs Down",
               "Error", "Help"]

# cancel-risk features (whole-week windows only)
RISK_PAGES = ["Downgrade", "Roll Advert", "Settings", "Thumbs Down"]
RISK_WINDOWS = {"all": None, "21d": 21, "14d": 14, "7d": 7}

# model
META = ["y", "returning", "cutoff"]
OLD_SETTING = {"max_leaf_nodes": 15, "min_samples_leaf": 300,
               "l2_regularization": 0.0, "max_features": 1.0}
LEARNING_RATE = 0.05
MAX_TREES = 500
TREE_STEPS = np.arange(25, MAX_TREES + 1, 25)
N_SETTINGS = 20
THRESHOLDS = np.round(np.arange(0.30, 0.701, 0.0125), 4)


# ------------------------------------------------------------ the features
def load_events(name):
    """Load an event log: one row per user action.

    Parameters
    ----------
    name : str
        ``"train"`` or ``"test"``.

    Returns
    -------
    pandas.DataFrame
        The events. Text columns are stored as categories to save memory, and
        a ``date`` column gives the day of each event.
    """
    events = pd.read_parquet(DATA / f"{name}.parquet", columns=COLUMNS)
    for col in ["userId", "page", "level", "gender", "auth", "artist"]:
        events[col] = events[col].astype("category")
    events["date"] = events["time"].dt.normalize()
    return events


def activity_features(events, cutoff):
    """Describe what each user did on the site before the cutoff.

    Only logged-in events strictly before ``cutoff`` are used. Counts are
    divided by the number of days (rates per day) or by the number of songs
    (rates per song), so that users seen for a short or a long time can be
    compared.

    Parameters
    ----------
    events : pandas.DataFrame
        Event log from ``load_events``.
    cutoff : pandas.Timestamp
        Only events before this moment are used.

    Returns
    -------
    pandas.DataFrame
        One row per user (index: user id as text), 102 columns.
    """
    d = events[(events["time"] < cutoff) & (events["auth"] == "Logged In")]
    d = d.assign(page=d["page"].astype(str), userId=d["userId"].astype(str))
    g = d.groupby("userId")
    out = pd.DataFrame({
        "first": g["time"].min(),
        "last": g["time"].max(),
        "reg": g["registration"].first(),
        "gender_m": g["gender"].first().astype(str).eq("M").astype(int),
    })
    level = d.sort_values("time").groupby("userId")["level"].last().astype(str)
    out["paid"] = level.reindex(out.index).eq("paid").astype(int)

    # how long ago things happened, in days
    out["recency"] = (cutoff - out["last"]) / DAY
    out["observed_days"] = (cutoff - out["first"]) / DAY
    out["account_age"] = (cutoff - out["reg"]) / DAY
    last_song = d[d["page"] == "NextSong"].groupby("userId")["time"].max()
    out["song_recency"] = (cutoff - last_song).reindex(out.index) / DAY
    for page in SINCE_PAGES:
        last_visit = d[d["page"] == page].groupby("userId")["time"].max()
        out[f"since_{page}"] = ((cutoff - last_visit) / DAY).reindex(out.index)

    # rates over the whole history and over the last 14 and 7 days
    for wname, w in WINDOWS.items():
        dw = d if w is None else d[d["time"] >= cutoff - pd.Timedelta(days=w)]
        # number of days the user could be seen in this window (at least 1)
        span = out["observed_days"].clip(upper=w if w else 1e9).clip(lower=1)
        counts = dw.groupby(["userId", "page"]).size().unstack(fill_value=0)
        counts = counts.reindex(index=out.index, columns=PAGES, fill_value=0)
        gw = dw.groupby("userId")
        sessions = gw["sessionId"].nunique().reindex(out.index).fillna(0)
        days = gw["date"].nunique().reindex(out.index).fillna(0)
        listen = gw["length"].sum().reindex(out.index).fillna(0) / 3600
        songs = counts["NextSong"]
        for page in PAGES:
            out[f"{wname}_{page}_perday"] = counts[page] / span
        n_events = gw.size().reindex(out.index).fillna(0)
        out[f"{wname}_events_perday"] = n_events / span
        out[f"{wname}_sessions_perday"] = sessions / span
        out[f"{wname}_activedays_frac"] = days / span
        out[f"{wname}_listen_h_perday"] = listen / span
        out[f"{wname}_songs_per_session"] = songs / sessions.replace(0, np.nan)
        for page in PER_SONG_PAGES:
            out[f"{wname}_{page}_per_song"] = counts[page] / songs.replace(0, np.nan)

    # trend: last-week rate divided by the whole-history rate (1 = no change)
    for f in ["events_perday", "NextSong_perday", "sessions_perday"]:
        usual = out[f"all_{f}"].replace(0, np.nan)
        out[f"trend_7d_{f}"] = out[f"7d_{f}"] / usual
    return out.drop(columns=["first", "last", "reg"])


def session_features(events, cutoff):
    """Describe each user's sessions and listening habits before the cutoff.

    Parameters
    ----------
    events : pandas.DataFrame
        Event log from ``load_events``.
    cutoff : pandas.Timestamp
        Only events before this moment are used.

    Returns
    -------
    pandas.DataFrame
        One row per user (index: user id as text), 10 columns.
    """
    d = events[(events["time"] < cutoff) & (events["auth"] == "Logged In")]
    uid = d["userId"].astype(str)
    # one row per session: its start, its end and its number of events
    s = (d.assign(uid=uid)
         .groupby(["uid", "sessionId"], observed=True)["time"]
         .agg(["min", "max", "size"]))
    s["dur_h"] = (s["max"] - s["min"]) / HOUR
    s = s.reset_index().sort_values(["uid", "min"])
    # days between the end of a session and the start of the next one
    s["gap_d"] = (s["min"] - s.groupby("uid")["max"].shift()) / DAY
    g = s.groupby("uid")
    out = pd.DataFrame({
        "sess_dur_mean": g["dur_h"].mean(),
        "sess_dur_last": g["dur_h"].last(),
        "sess_events_mean": g["size"].mean(),
        "sess_events_last": g["size"].last(),
        "gap_mean": g["gap_d"].mean(),
        "gap_last": g["gap_d"].last(),
        "gap_std": g["gap_d"].std(),
    })
    songs = d[d["page"] == "NextSong"]
    by_user = songs.assign(uid=uid.loc[songs.index]).groupby("uid")
    out["artist_variety"] = by_user["artist"].nunique() / by_user.size()
    levels = d.assign(uid=uid).groupby("uid")["level"].nunique()
    out["level_changed"] = (levels > 1).astype(int)
    out["hour_mean"] = d.assign(uid=uid).groupby("uid")["time"].apply(
        lambda t: t.dt.hour.mean())
    return out


def user_features(events, cutoff):
    """Join the activity and session features of every user.

    Parameters
    ----------
    events : pandas.DataFrame
        Event log from ``load_events``.
    cutoff : pandas.Timestamp
        Only events before this moment are used.

    Returns
    -------
    pandas.DataFrame
        One row per user, 112 columns.
    """
    X = activity_features(events, cutoff).join(session_features(events, cutoff),
                                               how="left")
    return X.replace([np.inf, -np.inf], np.nan)


def risk_events_of(events):
    """Keep what the cancel-risk features need, in time order per user.

    Parameters
    ----------
    events : pandas.DataFrame
        Event log from ``load_events``.

    Returns
    -------
    pandas.DataFrame
        Logged-in and cancellation events, sorted by user and then by time.
    """
    keep = events["auth"].isin(["Logged In", "Cancelled"])
    cols = ["userId", "page", "time", "level", "itemInSession"]
    risk = events.loc[keep, cols].astype({"userId": str, "page": str, "level": str})
    return risk.sort_values(["userId", "time", "itemInSession"])


def cancel_chances(risk_events):
    """Estimate how often a visit to a risk page is directly followed by Cancel.

    Parameters
    ----------
    risk_events : pandas.DataFrame
        Training events from ``risk_events_of``.

    Returns
    -------
    pandas.Series
        Chance per visit, indexed by (page, level).
    """
    next_page = risk_events.groupby("userId")["page"].shift(-1)
    visits = risk_events[risk_events["page"].isin(RISK_PAGES)]
    followed_by_cancel = next_page.loc[visits.index] == "Cancel"
    return followed_by_cancel.groupby([visits["page"], visits["level"]]).mean()


def risk_features(risk_events, cutoff, chances):
    """Compute each user's expected number of cancellations per day.

    Every visit to a risk page counts with its chance of being followed by
    Cancel. The sum, divided by the number of days, is computed over the whole
    history and over the last 21, 14 and 7 days. The number of visits per day
    to each risk page is added too.

    Parameters
    ----------
    risk_events : pandas.DataFrame
        Events from ``risk_events_of``.
    cutoff : pandas.Timestamp
        Only events before this moment are used.
    chances : pandas.Series
        Output of ``cancel_chances``.

    Returns
    -------
    pandas.DataFrame
        One row per user still subscribed at the cutoff, 22 columns.
    """
    before = risk_events[risk_events["time"] < cutoff]
    gone = before.loc[before["page"] == CHURN_PAGE, "userId"].unique()
    d = before[~before["userId"].isin(gone)]
    first = d.groupby("userId")["time"].min()
    last_level = d.groupby("userId")["level"].last()
    users = first.index
    out = pd.DataFrame(index=users)

    visits = d[d["page"].isin(RISK_PAGES)]
    chance = chances.reindex(list(zip(visits["page"], visits["level"])))
    chance = pd.Series(chance.to_numpy(), index=visits.index).fillna(0)
    visits = visits.assign(w=chance)
    for name, win in RISK_WINDOWS.items():
        if win is None:
            days = ((cutoff - first) / DAY).clip(lower=1)
            vw = visits
        else:
            days = pd.Series(float(win), index=users)
            days = np.minimum(days, ((cutoff - first) / DAY).clip(lower=1))
            vw = visits[visits["time"] >= cutoff - win * DAY]
        expected = vw.groupby("userId")["w"].sum().reindex(users).fillna(0)
        out[f"risk_{name}"] = expected / days
        for page in RISK_PAGES:
            n = vw[vw["page"] == page].groupby("userId").size()
            out[f"risk_visits_{name}_{page}"] = n.reindex(users).fillna(0) / days

    # the same expected cancellations, counted only in the current level
    current = d.groupby("userId")["level"].transform("last")
    same_level = d[d["level"] == current]
    level_start = same_level.groupby("userId")["time"].min()
    level_days = ((cutoff - level_start) / DAY).clip(lower=1).reindex(users)
    level_visits = visits[visits.index.isin(same_level.index)]
    expected = level_visits.groupby("userId")["w"].sum().reindex(users).fillna(0)
    out["risk_current_level"] = expected / level_days
    out["paid_now"] = (last_level == "paid").astype(int)
    return out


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
    fig.savefig(DATA / "learning_curves.png", dpi=120)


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
    candidates = [c for c in folds[0][0].columns if c not in META]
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
    print("wrote learning_curves.png", flush=True)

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
    sub.to_csv(DATA / "submission_final.csv", index=False)
    print(f"\nwrote submission_final.csv: {len(full)} training rows, "
          f"{len(sub)} test users, {sub['target'].mean():.1%} predicted to churn")


if __name__ == "__main__":
    main()
