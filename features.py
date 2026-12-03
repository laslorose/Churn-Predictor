"""Shared functions to build the churn dataset from the event log.

The task is to predict which users cancel in the 10 days after a cutoff date.
To train a model, we reproduce this setting on the training log: the features
only use the events before a cutoff, and the label says whether the user
reaches the page "Cancellation Confirmation" in the 10 days after it.

Both notebooks import these functions, so a change here is used everywhere:

    from features import make_features, make_labels
"""
import pandas as pd

CHURN_PAGE = "Cancellation Confirmation"


def make_features(df, cutoff):
    """Build one row of features per user from the events before cutoff.

    Parameters
    ----------
    df : DataFrame
        Event log with the columns userId, page, time and level.
    cutoff : Timestamp
        Only the events strictly before this date are used.

    Returns
    -------
    X : DataFrame
        One row per user still subscribed at the cutoff, indexed by userId,
        with only numerical columns.
    """
    before = df[df["time"] < cutoff].sort_values("time")
    # users who cancelled before the cutoff are already gone
    gone = before.loc[before["page"] == CHURN_PAGE, "userId"]
    before = before[~before["userId"].isin(gone)]

    page = before["page"]
    last_week = before["time"] >= cutoff - pd.Timedelta(days=7)
    flags = before.assign(
        song=page == "NextSong",
        ad=page == "Roll Advert",
        thumbs_down=page == "Thumbs Down",
        thumbs_up=page == "Thumbs Up",
        downgrade=page == "Downgrade",
        paid=before["level"] == "paid",
        song_last_week=(page == "NextSong") & last_week,
    )
    users = flags.groupby("userId").agg(
        n_songs=("song", "sum"),
        n_ads=("ad", "sum"),
        n_thumbs_down=("thumbs_down", "sum"),
        n_thumbs_up=("thumbs_up", "sum"),
        n_downgrade=("downgrade", "sum"),
        songs_last_week=("song_last_week", "sum"),
        paid=("paid", "last"),  # level at the last event before the cutoff
        first_seen=("time", "min"),
        last_seen=("time", "max"),
    )

    one_day = pd.Timedelta(days=1)
    days_observed = ((cutoff - users["first_seen"]) / one_day).clip(lower=1)
    songs_per_day = users["n_songs"] / days_observed

    X = pd.DataFrame(index=users.index)
    X["days_since_last"] = (cutoff - users["last_seen"]) / one_day
    X["songs_per_day"] = songs_per_day
    X["ads_per_song"] = users["n_ads"] / users["n_songs"]
    X["thumbs_down_per_song"] = users["n_thumbs_down"] / users["n_songs"]
    X["thumbs_up_per_song"] = users["n_thumbs_up"] / users["n_songs"]
    X["downgrade_per_day"] = users["n_downgrade"] / days_observed
    # > 1: listens more than usual in the last week, < 1: less than usual
    X["recent_vs_usual"] = (users["songs_last_week"] / 7) / songs_per_day
    X["paid"] = users["paid"].astype(int)
    # a user without songs gives 0 / 0: replace these missing values by 0
    return X.fillna(0)


def make_labels(df, users, cutoff, horizon_days=10):
    """Return 1 for the users who cancel in the horizon after cutoff, else 0.

    Parameters
    ----------
    df : DataFrame
        Event log with the columns userId, page and time.
    users : Index
        The users to label, usually the index returned by make_features.
    cutoff : Timestamp
        Start of the period in which we look for cancellations.
    horizon_days : int, default=10
        Length of that period, in days.

    Returns
    -------
    y : Series
        0/1 label for each user, indexed like users.
    """
    end = cutoff + pd.Timedelta(days=horizon_days)
    after = df[(df["time"] >= cutoff) & (df["time"] < end)]
    churned = after.loc[after["page"] == CHURN_PAGE, "userId"]
    return pd.Series(users.isin(churned).astype(int), index=users)
