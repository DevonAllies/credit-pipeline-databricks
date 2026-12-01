"""Tests for src/scorecard.py, the functions shared by training (04_scorecard)
and the monthly scoring job (05_score_loans). Plain pandas, so no Spark needed:
run with `python -m pytest tests/test_scorecard.py` from the repository root.
"""
import json

import numpy as np
import pandas as pd
import pytest

from src.scorecard import add_employer_group, assign_bin, score, assign_band, psi


# The real band cut-offs from training (see the README)
BANDS = pd.DataFrame({
    "band": ["E", "D", "C", "B", "A"],
    "lower": [-np.inf, 513, 526, 536, 547],
    "upper": [513, 526, 536, 547, np.inf],
    "dev_share": [0.2, 0.2, 0.2, 0.2, 0.2],
})


# add_employer_group ----------------------------------------------------------

def test_pensioner_and_informal_are_merged():
    df = pd.DataFrame({"employer_type": ["Pensioner", "Informal", "Self-employed", "Permanent - private"]})
    out = add_employer_group(df)
    assert out["employer_group"].tolist() == [
        "Informal / Pensioner", "Informal / Pensioner", "Self-employed", "Permanent - private"]


def test_add_employer_group_leaves_the_input_unchanged():
    df = pd.DataFrame({"employer_type": ["Pensioner"]})
    add_employer_group(df)
    assert list(df.columns) == ["employer_type"]


# assign_bin ------------------------------------------------------------------

def test_numeric_bins_are_right_closed_and_missing_gets_its_own_bin():
    edges = [-np.inf, 0.12, np.inf]
    s = pd.Series([0.05, 0.12, 0.30, np.nan])
    assert assign_bin(s, edges).tolist() == ["(-inf, 0.12]", "(-inf, 0.12]", "(0.12, inf]", "Missing"]


def test_categorical_bins_use_the_value_and_missing_gets_its_own_bin():
    s = pd.Series(["Contract", None, np.nan])
    assert assign_bin(s).tolist() == ["Contract", "Missing", "Missing"]


def test_edges_reloaded_from_json_give_the_same_bins():
    # Training bins with NumPy edges; the monthly job loads them back from
    # MLflow's edges.json as plain floats. The bin labels must match exactly,
    # or no applicant would find their points on the card.
    edges = np.array([-np.inf, 0.0849, 0.12, 0.179, np.inf])
    reloaded = json.loads(json.dumps([float(x) for x in edges]))
    s = pd.Series([0.01, 0.0849, 0.1, 0.15, 0.5, np.nan])
    assert assign_bin(s, reloaded).tolist() == assign_bin(s, edges).tolist()


# score -----------------------------------------------------------------------

@pytest.fixture
def card():
    edges = {"bureau_score": [-np.inf, 600, np.inf], "employer_group": None}
    rows = [
        ("bureau_score", "(-inf, 600.0]", 155),
        ("bureau_score", "(600.0, inf]", 202),
        ("employer_group", "Self-employed", 170),
        ("employer_group", "Permanent - government", 180),
    ]
    points = pd.DataFrame(rows, columns=["feature", "bin", "points"])
    return points, edges


def test_score_adds_the_points_for_each_feature(card):
    points, edges = card
    df = pd.DataFrame({"bureau_score": [550, 650],
                       "employer_group": ["Self-employed", "Permanent - government"]})
    assert score(df, points, edges, neutral=176).tolist() == [155 + 170, 202 + 180]


def test_a_bin_not_on_the_card_gets_neutral_points(card):
    # A missing bureau score (the "Missing" bin isn't on this card) and an
    # employer type the card has never seen both get the neutral value.
    points, edges = card
    df = pd.DataFrame({"bureau_score": [np.nan], "employer_group": ["Contract"]})
    assert score(df, points, edges, neutral=176).tolist() == [176 + 176]


def test_score_keeps_the_input_row_order_and_index(card):
    points, edges = card
    df = pd.DataFrame({"bureau_score": [650, 550], "employer_group": ["Self-employed"] * 2},
                      index=[10, 3])
    out = score(df, points, edges, neutral=176)
    assert out.index.tolist() == [10, 3]
    assert out.tolist() == [202 + 170, 155 + 170]


# assign_band -----------------------------------------------------------------

def test_bands_follow_the_cut_offs():
    scores = pd.Series([480.0, 520.0, 530.0, 540.0, 600.0])
    assert assign_band(scores, BANDS).tolist() == ["E", "D", "C", "B", "A"]


def test_a_score_on_a_cut_off_goes_to_the_lower_band():
    scores = pd.Series([513.0, 514.0, 547.0, 548.0])
    assert assign_band(scores, BANDS).tolist() == ["E", "D", "B", "A"]


def test_band_table_order_does_not_matter():
    shuffled = BANDS.sample(frac=1, random_state=1)
    scores = pd.Series([480.0, 520.0, 530.0, 540.0, 600.0])
    assert assign_band(scores, shuffled).tolist() == ["E", "D", "C", "B", "A"]


# psi -------------------------------------------------------------------------

def test_psi_is_zero_when_the_mix_has_not_changed():
    dev = pd.Series([0.2] * 5, index=list("EDCBA"))
    assert psi(dev, dev.copy()) == pytest.approx(0.0)


def test_psi_matches_a_hand_calculation():
    dev = pd.Series([0.5, 0.5], index=["A", "B"])
    actual = pd.Series([0.6, 0.4], index=["A", "B"])
    expected = (0.6 - 0.5) * np.log(0.6 / 0.5) + (0.4 - 0.5) * np.log(0.4 / 0.5)
    assert psi(dev, actual) == pytest.approx(expected)


def test_psi_matches_bands_by_name_not_position():
    # value_counts() sorts by frequency, so the bands rarely arrive in order
    dev = pd.Series([0.1, 0.2, 0.3, 0.4], index=list("EDCB"))
    actual = pd.Series([0.4, 0.3, 0.2, 0.1], index=list("BCDE"))
    assert psi(dev, actual) == pytest.approx(0.0)


def test_psi_handles_a_band_with_no_applications():
    # A small month can leave a band empty; PSI must stay finite and flag it
    dev = pd.Series([0.2] * 5, index=list("EDCBA"))
    actual = pd.Series([0.25] * 4, index=list("EDCB"))
    result = psi(dev, actual)
    assert np.isfinite(result)
    assert result > 0.25
