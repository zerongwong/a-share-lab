"""Synthetic plumbing/boundary tests, not evidence of investment returns."""

import json
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import pytest

from ashare_lab.analytics.continuous_signals import (
    CONTINUOUS_SIGNAL_CONTRACT,
    PREVIOUS_CONTINUOUS_SIGNAL_CONTRACT,
    assess_continuous_entry,
)
from ashare_lab.analytics.entry_location_review import (
    ENTRY_LOCATION_REVIEW_METHOD_VERSION,
    assess_entry_location,
)
from ashare_lab.analytics.medium_term_stage import assess_medium_term_stage
from ashare_lab.analytics.multi_timeframe import assess_multi_timeframe
from ashare_lab.services.build_midterm_portfolio import _returns_at_cutoff

CUTOFF = pd.Timestamp("2026-09-16")


def _history(*, retest=False, latest=10.20):
    dates = pd.bdate_range(end=CUTOFF, periods=160)
    close, activity = np.full(160, 10.0), np.full(160, 100.0)
    event = -3 if retest else -1
    close[event], activity[event] = latest, 150.0
    if retest:
        close[-2:] = [10.08, 10.10]
    frame = pd.DataFrame({
        "trade_date": dates, "open": close, "high": close + 0.04,
        "low": close - 0.04, "close": close, "volume_shares": activity,
    })
    if retest:
        frame.loc[len(frame) - 1, "open"] = 10.07
    return frame


def _assessments(frame, *, previous=False):
    timeframe = assess_multi_timeframe(
        frame, as_of=CUTOFF, holding_weeks=4,
        signal_contract=(PREVIOUS_CONTINUOUS_SIGNAL_CONTRACT if previous
                         else CONTINUOUS_SIGNAL_CONTRACT),
    )
    close = pd.Series(frame["close"].to_numpy(dtype=float),
                      index=pd.DatetimeIndex(frame["trade_date"]).normalize()).sort_index()
    returns = close.pct_change(fill_method=None).dropna()
    return timeframe, assess_medium_term_stage((1.0 + returns).cumprod())


@pytest.mark.parametrize("retest", [False, True])
def test_original_admission_passes_and_has_finite_same_source_ratios(retest):
    frame = _history(retest=retest)
    timeframe, stage = _assessments(frame)
    assert assess_continuous_entry(stage, timeframe).qualified
    review = assess_entry_location(frame, as_of=CUTOFF, timeframe=timeframe, stage=stage)
    assert review.status == "original_v5_gate_pass"
    assert review.reasons == ()
    assert review.method_version == ENTRY_LOCATION_REVIEW_METHOD_VERSION
    assert review.entry_method_version == "continuous-signal-v5"
    assert review.data_cutoff == "2026-09-16"
    assert review.breakout_lookback_sessions == 60
    assert review.distance_to_breakout == pytest.approx(
        frame.close.iloc[-1] / timeframe.structure.breakout_line - 1)
    assert review.distance_to_ma20 == stage.distance_ma20
    assert review.distance_to_ma60 == stage.distance_ma60
    assert review.return_60 == stage.return_60
    assert review.return_120 == stage.return_120
    assert review.structural_risk_fraction is None
    assert review.structure_distance_is_hard_gate is False
    json.dumps(asdict(review), allow_nan=False)


def test_overheated_breakout_remains_blocked_by_original_v5():
    frame = _history(latest=12.0)
    timeframe, stage = _assessments(frame)
    assert not assess_continuous_entry(stage, timeframe).qualified
    review = assess_entry_location(frame, as_of=CUTOFF)
    assert review.status == "blocked"
    assert "entry_extension_exceeds_existing_limits" in review.reasons
    assert review.distance_to_ma20 > 0.10


def test_unstabilized_retest_remains_blocked():
    frame = _history(retest=True)
    frame.loc[len(frame) - 1, "open"] = 10.12
    review = assess_entry_location(frame, as_of=CUTOFF)
    assert review.status == "blocked"
    assert "daily_execution_of_confirmed_daily_structure_required" in review.reasons


def test_nominal_price_and_long_ago_low_are_not_new_hard_gates():
    frame = _history()
    frame.loc[:19, ["open", "high", "low", "close"]] *= 0.1
    frame[["open", "high", "low", "close"]] *= 100
    assert assess_entry_location(frame, as_of=CUTOFF).status == "original_v5_gate_pass"


def test_structural_distance_over_eight_percent_is_information_only():
    review = assess_entry_location(
        _history(), as_of=CUTOFF,
        structural_reference_price=8.0, structural_reference_cutoff=CUTOFF,
    )
    assert review.status == "original_v5_gate_pass"
    assert review.structural_risk_fraction == pytest.approx((10.20 - 8.0) / 10.20)
    assert review.structural_risk_fraction > 0.08
    assert review.structure_distance_is_hard_gate is False


@pytest.mark.parametrize("kwargs", [
    {"structural_reference_price": 8.0},
    {"structural_reference_cutoff": CUTOFF},
    {"structural_reference_price": 8.0,
     "structural_reference_cutoff": "2026-09-15"},
])
def test_incomplete_structural_source_does_not_claim_risk_qualification(kwargs):
    review = assess_entry_location(_history(), as_of=CUTOFF, **kwargs)
    assert review.status == "original_v5_gate_pass"
    assert review.structural_risk_fraction is None
    assert "location_structural_reference_source_incomplete" in review.reasons


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, True, "8", 11.0])
def test_corrupt_structural_reference_cannot_pass(value):
    review = assess_entry_location(
        _history(), as_of=CUTOFF,
        structural_reference_price=value, structural_reference_cutoff=CUTOFF,
    )
    assert review.status == "unknown"
    assert review.structural_risk_fraction is None


def test_future_structural_reference_cannot_pass():
    review = assess_entry_location(
        _history(), as_of=CUTOFF,
        structural_reference_price=8.0, structural_reference_cutoff="2026-09-17",
    )
    assert review.status == "unknown"


def test_future_price_rows_are_not_used_and_input_is_not_mutated():
    frame = _history()
    future = pd.DataFrame({
        "trade_date": [pd.Timestamp("2026-09-17")], "open": [float("nan")],
        "high": [float("inf")], "low": [-1], "close": [1000.0],
        "volume_shares": [-1],
    })
    combined = pd.concat([frame, future], ignore_index=True)
    original = combined.copy(deep=True)
    assert assess_entry_location(combined, as_of=CUTOFF) == assess_entry_location(frame, as_of=CUTOFF)
    pd.testing.assert_frame_equal(combined, original)


@pytest.mark.parametrize("change,reason", [
    ({"as_of": pd.Timestamp("2026-09-17")}, "location_timeframe_cutoff_mismatch"),
    ({"data_cutoff": pd.Timestamp("2026-09-17")}, "location_timeframe_cutoff_mismatch"),
    ({"method_version": "other-version"}, "location_timeframe_contract_mismatch"),
    ({"contract": replace(CONTINUOUS_SIGNAL_CONTRACT, structure_lookback_bars=30)},
     "location_timeframe_contract_mismatch"),
    ({"score": float("nan")}, "location_non_finite_timeframe"),
    ({"weekly_cutoff": pd.Timestamp("2026-09-18")}, "location_timeframe_source_mismatch"),
])
def test_wrong_precomputed_timeframe_cannot_pass(change, reason):
    frame = _history()
    timeframe, _ = _assessments(frame)
    review = assess_entry_location(frame, as_of=CUTOFF, timeframe=replace(timeframe, **change))
    assert review.status == "unknown"
    assert review.reasons == (reason,)


def test_v4_assessment_cannot_masquerade_as_v5():
    frame = _history()
    timeframe, _ = _assessments(frame, previous=True)
    assert assess_entry_location(frame, as_of=CUTOFF, timeframe=timeframe).status == "unknown"


@pytest.mark.parametrize("changes", [
    {"distance_ma20": float("nan")}, {"return_60": float("inf")},
    {"return_120": 0.80}, {"hard_freeze_new_entry": True},
])
def test_non_finite_or_other_source_stage_cannot_pass(changes):
    frame = _history()
    _, stage = _assessments(frame)
    review = assess_entry_location(frame, as_of=CUTOFF, stage=replace(stage, **changes))
    assert review.status == "unknown"


def test_oversized_precomputed_numeric_evidence_is_unknown_not_overflow():
    frame = _history()
    timeframe, stage = _assessments(frame)
    assert assess_entry_location(
        frame, as_of=CUTOFF, timeframe=replace(timeframe, score=10**400),
    ).status == "unknown"
    assert assess_entry_location(
        frame, as_of=CUTOFF, stage=replace(stage, return_60=10**400),
    ).status == "unknown"


def test_oversized_structural_reference_is_unknown_not_overflow():
    review = assess_entry_location(
        _history(), as_of=CUTOFF,
        structural_reference_price=10**400, structural_reference_cutoff=CUTOFF,
    )
    assert review.status == "unknown"
    assert review.reasons == ("location_structural_reference_invalid",)


@pytest.mark.parametrize("change", ["nan", "inf", "negative", "ohlc", "duplicate", "date"])
def test_bad_price_evidence_cannot_pass(change):
    frame = _history()
    if change in {"nan", "inf", "negative"}:
        frame.loc[len(frame) - 1, "close"] = {
            "nan": float("nan"), "inf": float("inf"), "negative": -1.0,
        }[change]
    elif change == "ohlc":
        frame.loc[len(frame) - 1, "high"] = 1.0
    elif change == "duplicate":
        frame = pd.concat([frame, frame.tail(1)], ignore_index=True)
    else:
        frame.loc[len(frame) - 1, "trade_date"] = pd.NaT
    review = assess_entry_location(frame, as_of=CUTOFF)
    assert review.status == "unknown"
    json.dumps(asdict(review), allow_nan=False)


def test_stale_insufficient_and_invalid_cutoffs_cannot_pass():
    frame = _history()
    assert assess_entry_location(frame.iloc[:-1], as_of=CUTOFF).status == "unknown"
    assert assess_entry_location(frame.tail(100), as_of=CUTOFF).status == "unknown"
    assert assess_entry_location(frame, as_of="bad-date").data_cutoff is None
    assert assess_entry_location(frame, as_of=pd.NaT).status == "unknown"


def test_optional_assessments_must_be_complete_dataclasses():
    frame = _history()
    assert assess_entry_location(frame, as_of=CUTOFF, stage={}).status == "unknown"
    assert assess_entry_location(frame, as_of=CUTOFF, timeframe={}).status == "unknown"


@pytest.mark.parametrize("column", ["open", "high", "low", "close", "volume_shares", "amount_cny"])
@pytest.mark.parametrize("value", [True, False, np.bool_(True), np.bool_(False)])
def test_effective_boolean_price_or_activity_never_passes(column, value):
    frame = _history()
    if column not in frame:
        frame[column] = 100.0
    frame[column] = frame[column].astype(object)
    frame.loc[0, column] = value
    assert assess_entry_location(frame, as_of=CUTOFF).status == "unknown"


def test_boolean_fields_only_in_future_rows_do_not_change_earlier_evidence():
    frame = _history().astype({"volume_shares": object, "close": object})
    future = frame.tail(1).copy()
    future["trade_date"] = CUTOFF + pd.Timedelta(days=1)
    future["volume_shares"], future["close"] = True, False
    combined = pd.concat([frame, future], ignore_index=True)
    assert assess_entry_location(combined, as_of=CUTOFF) == assess_entry_location(frame, as_of=CUTOFF)


def test_python_boolean_numeric_equality_cannot_impersonate_same_source():
    frame = _history()
    timeframe, stage = _assessments(frame)
    assert timeframe.incomplete_week_excluded is True
    assert stage.hard_freeze_new_entry is False
    # Dataclass/Python equality alone regards both replacements as equal.
    assert replace(timeframe, incomplete_week_excluded=1.0) == timeframe
    assert replace(stage, hard_freeze_new_entry=0.0) == stage
    assert assess_entry_location(
        frame, as_of=CUTOFF, timeframe=replace(timeframe, incomplete_week_excluded=1.0),
    ).status == "unknown"
    assert assess_entry_location(
        frame, as_of=CUTOFF, stage=replace(stage, hard_freeze_new_entry=0.0),
    ).status == "unknown"
    assert assess_entry_location(
        frame, as_of=CUTOFF, stage=replace(stage, distance_ma20=True),
    ).status == "unknown"


def _synthetic_path(case):
    """Twenty scaled/noisy variations of twelve formation paths: no real data."""
    rng = np.random.default_rng(case)
    periods = (160, 200, 260)[case % 3]
    close = np.full(periods, 10.0)
    close[:periods - 70] += rng.uniform(-0.02, 0.02, periods - 70)
    activity = np.full(periods, 100.0)
    kind = case % 12
    event = -3 if kind in {1, 2, 3} else -1
    close[event], activity[event] = 10.20, 150.0
    if kind in {1, 2, 3}:
        close[-2:] = [10.08, 10.10]
    elif kind == 4:
        activity[:] = 100.0
    elif kind == 5:
        close[-1] = 12.0
    elif kind == 6:
        close[-5:] = [10.0, 9.98, 9.96, 9.95, 9.94]
    elif kind == 7:
        close[:periods - 60] = np.linspace(5.0, 10.0, periods - 60)
    elif kind == 8:
        close[-61] = 5.0
    elif kind == 9:
        close[-121] = 5.0
    elif kind == 10:
        close[:] = 20.0
        close[-60:-20], close[-20:] = 10.0, 14.0
    elif kind == 11:
        close[-1] = 11.2
    frame = pd.DataFrame({
        "trade_date": pd.bdate_range(end=CUTOFF, periods=periods),
        "open": close, "high": close + 0.04, "low": close - 0.04,
        "close": close, "volume_shares": activity,
    })
    if kind in {1, 2, 3}:
        frame.loc[periods - 1, "open"] = 10.12 if kind == 2 else 10.07
    if kind == 3:
        frame.loc[periods - 2, "low"] = 9.70
    scale = float(rng.uniform(0.2, 80.0))
    frame[["open", "high", "low", "close"]] *= scale
    return frame


def test_240_synthetic_paths_match_original_v5_gates_and_service_stage_exactly():
    """Plumbing parity only: these are not returns or a profitability backtest."""
    states = set()
    for case in range(240):
        frame = _synthetic_path(case)
        timeframe = assess_multi_timeframe(
            frame, as_of=CUTOFF, holding_weeks=4, signal_contract=CONTINUOUS_SIGNAL_CONTRACT,
        )
        stage = assess_medium_term_stage((1.0 + _returns_at_cutoff(frame, CUTOFF)).cumprod())
        admission = assess_continuous_entry(stage, timeframe)
        review = assess_entry_location(frame, as_of=CUTOFF, timeframe=timeframe, stage=stage)
        expected = "original_v5_gate_pass" if admission.qualified else "blocked"
        assert review.status == expected, f"synthetic case {case}: {review.reasons}"
        assert review.reasons == admission.reasons
        assert review.distance_to_ma20 == stage.distance_ma20
        assert review.distance_to_ma60 == stage.distance_ma60
        assert review.return_60 == stage.return_60
        assert review.return_120 == stage.return_120
        json.dumps(asdict(review), allow_nan=False)
        states.add(review.status)
    assert states == {"original_v5_gate_pass", "blocked"}
