import numpy as np
import pandas as pd

EMP_MAP = {
    "Pensioner": "Informal / Pensioner",
    "Informal": "Informal / Pensioner",
}


def add_employer_group(df):
    df = df.copy()
    df["employer_group"] = (
        df["employer_type"].replace(EMP_MAP)
    )
    return df


def assign_bin(series, edges=None):
    if edges is None:
        binned = series.astype(str)
    else:
        binned = pd.cut(series, bins=edges)
        binned = binned.astype(str)
    return binned.where(
        series.notna(), "Missing"
    )


def score(df, card, edges, neutral):
    total = pd.Series(0.0, index=df.index)
    for f, f_edges in edges.items():
        bins = assign_bin(df[f], f_edges)
        pts = (
            card[card["feature"] == f]
            .set_index("bin")["points"]
        )
        total += bins.map(pts).fillna(neutral)
    return total


def assign_band(scores, bands):
    bands = bands.sort_values("lower")
    cut_edges = (
        [bands["lower"].iloc[0]]
        + bands["upper"].tolist()
    )
    return pd.cut(
        scores,
        bins=cut_edges,
        labels=bands["band"].tolist(),
    ).astype(str)


def psi(expected, actual):
    a, e = actual.align(
        expected, fill_value=0.0001
    )
    return float(((a - e) * np.log(a / e)).sum())