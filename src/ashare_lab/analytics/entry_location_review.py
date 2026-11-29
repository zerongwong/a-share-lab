"""Derived V5 entry-location evidence, not a new selection or selling rule.

The existing V5 admission function owns every hard gate. This pure review
recomputes its evidence at one completed-daily cutoff, before a publisher adds
event categories or colours. Passing means only that the original technical
gate passed; it does not establish tradability, financial safety or a fill.

Distances and returns are ratios (0.01 means 1%). Optional structural distance
uses the completed close, not an actual investment cost or a planned fill. It
is information only and can never introduce an eight-percent admission cap.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from numbers import Real
from typing import Literal

import numpy as np
import pandas as pd

# isort: split
from ashare_lab.analytics.continuous_signals import (
    CONTINUOUS_METHOD_VERSION,
    CONTINUOUS_SIGNAL_CONTRACT,
    assess_continuous_entry,
)
from ashare_lab.analytics.medium_term_stage import (
    MediumTermStageAssessment,
    assess_medium_term_stage,
)
from ashare_lab.analytics.multi_timeframe import (
    MULTI_TIMEFRAME_METHOD_VERSION,
    MultiTimeframeAssessment,
    MultiTimeframeDataError,
    assess_multi_timeframe,
    build_completed_timeframes,
)

ENTRY_LOCATION_REVIEW_METHOD_VERSION = "entry-location-review-v1.0.0"
LocationReviewStatus = Literal["original_v5_gate_pass", "blocked", "unknown"]


@dataclass(frozen=True, slots=True)
class EntryLocationReview:
    status: LocationReviewStatus
    reasons: tuple[str, ...]
    data_cutoff: str | None
    distance_to_breakout: float | None = None
    distance_to_ma20: float | None = None
    distance_to_ma60: float | None = None
    return_60: float | None = None
    return_120: float | None = None
    structural_risk_fraction: float | None = None
    structure_distance_is_hard_gate: bool = False
    breakout_lookback_sessions: int = 60
    entry_method_version: str = "continuous-signal-v5"
    method_version: str = ENTRY_LOCATION_REVIEW_METHOD_VERSION


def _cutoff(value: object) -> pd.Timestamp | None:
    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if pd.isna(result):
        return None
    if result.tzinfo is not None:
        result = result.tz_localize(None)
    return result.normalize()


def _finite_evidence(value: object) -> bool:
    """Reject non-finite nested evidence before dataclass equality checks."""
    if isinstance(value, dict):
        return all(_finite_evidence(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite_evidence(item) for item in value)
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            return isfinite(value)
        except (TypeError, ValueError, OverflowError):
            return False
    return True


def _same_evidence(expected: object, supplied: object) -> bool:
    """Compare complete evidence without Python's bool/numeric equality alias."""
    if type(expected) is not type(supplied):
        return False
    if isinstance(expected, dict):
        return expected.keys() == supplied.keys() and all(
            _same_evidence(value, supplied[key]) for key, value in expected.items()
        )
    if isinstance(expected, (tuple, list)):
        return len(expected) == len(supplied) and all(
            _same_evidence(left, right) for left, right in zip(expected, supplied, strict=True)
        )
    return bool(expected == supplied)


def _boolean_price_input(frame: pd.DataFrame, cutoff: pd.Timestamp) -> bool:
    """Boolean values are not prices/activity, even when numeric coercion works."""
    dates = pd.to_datetime(frame["trade_date"], errors="coerce")
    dates = dates.dt.tz_localize(None).dt.normalize()
    active = frame.loc[dates <= cutoff]
    return any(
        isinstance(value, (bool, np.bool_))
        for column in ("open", "high", "low", "close", "volume_shares", "amount_cny")
        if column in active
        for value in active[column]
    )


def _unknown(cutoff: pd.Timestamp | None, reason: str) -> EntryLocationReview:
    return EntryLocationReview(
        status="unknown", reasons=(reason,),
        data_cutoff=None if cutoff is None else cutoff.date().isoformat(),
    )


def assess_entry_location(
    frame: pd.DataFrame,
    *,
    as_of: object,
    timeframe: MultiTimeframeAssessment | None = None,
    stage: MediumTermStageAssessment | None = None,
    structural_reference_price: float | None = None,
    structural_reference_cutoff: object | None = None,
) -> EntryLocationReview:
    """Review the unchanged V5 admission with same-cutoff derived distances.

    Future price rows are sliced out by the existing timeframe preparation.
    Optional precomputed assessments must equal a fresh same-source result;
    passing a different contract, future assessment or NaN cannot assert PASS.
    The stage follows the portfolio service's ``pct_change().dropna()`` then
    cumulative-product path exactly, including its first-return omission.

    An optional structural reference requires its complete as-of snapshot
    cutoff. Missing source context leaves its information null, not a safety
    claim. An explicitly future or corrupt reference is unknown evidence.
    No files, network, credentials, ledgers or notification systems are used.
    """
    cutoff = _cutoff(as_of)
    if cutoff is None:
        return _unknown(None, "location_invalid_as_of")
    if (CONTINUOUS_METHOD_VERSION != "continuous-signal-v5"
            or CONTINUOUS_SIGNAL_CONTRACT.structure_lookback_bars != 60):
        return _unknown(cutoff, "location_v5_contract_unavailable")
    if timeframe is not None:
        if not isinstance(timeframe, MultiTimeframeAssessment):
            return _unknown(cutoff, "location_timeframe_type_invalid")
        if (timeframe.method_version != MULTI_TIMEFRAME_METHOD_VERSION
                or timeframe.contract != CONTINUOUS_SIGNAL_CONTRACT):
            return _unknown(cutoff, "location_timeframe_contract_mismatch")
        if timeframe.as_of != cutoff or timeframe.data_cutoff != cutoff:
            return _unknown(cutoff, "location_timeframe_cutoff_mismatch")
        if not _finite_evidence(asdict(timeframe)):
            return _unknown(cutoff, "location_non_finite_timeframe")
    if stage is not None and not isinstance(stage, MediumTermStageAssessment):
        return _unknown(cutoff, "location_stage_type_invalid")
    if stage is not None and not _finite_evidence(asdict(stage)):
        return _unknown(cutoff, "location_non_finite_stage")
    try:
        bars = build_completed_timeframes(frame, as_of=cutoff)
        if _boolean_price_input(frame, cutoff):
            return _unknown(cutoff, "location_boolean_price_or_activity")
        if bars.data_cutoff != cutoff:
            return _unknown(cutoff, "location_price_cutoff_mismatch")
        if len(bars.daily) < CONTINUOUS_SIGNAL_CONTRACT.minimum_daily_sessions:
            return _unknown(cutoff, "location_insufficient_daily_history")
        calculated_timeframe = assess_multi_timeframe(
            bars.daily, as_of=cutoff, holding_weeks=4,
            signal_contract=CONTINUOUS_SIGNAL_CONTRACT,
        )
        # Match build_midterm_portfolio._returns_at_cutoff, not an alternative
        # raw-close stage path whose rounding or first observation may differ.
        clean = pd.Series(
            bars.daily["close"].to_numpy(dtype=float),
            index=pd.DatetimeIndex(bars.daily["trade_date"]).normalize(),
        )
        returns = clean.pct_change(fill_method=None).dropna()
        calculated_stage = assess_medium_term_stage((1.0 + returns).cumprod())
    except (MultiTimeframeDataError, TypeError, ValueError, KeyError, OverflowError):
        return _unknown(cutoff, "location_price_evidence_invalid")
    if (not _finite_evidence(asdict(calculated_timeframe))
            or not _finite_evidence(asdict(calculated_stage))):
        return _unknown(cutoff, "location_calculated_evidence_non_finite")
    if timeframe is not None and not _same_evidence(asdict(calculated_timeframe), asdict(timeframe)):
        return _unknown(cutoff, "location_timeframe_source_mismatch")
    if stage is not None and not _same_evidence(asdict(calculated_stage), asdict(stage)):
        return _unknown(cutoff, "location_stage_source_mismatch")
    admission = assess_continuous_entry(calculated_stage, calculated_timeframe)
    latest = float(clean.iloc[-1])
    line = calculated_timeframe.structure.breakout_line
    distance = (latest / line - 1.0
                if line is not None and isfinite(line) and line > 0 else None)
    metrics = (distance, calculated_stage.distance_ma20, calculated_stage.distance_ma60,
               calculated_stage.return_60, calculated_stage.return_120)
    if admission.qualified and any(value is None or not isfinite(value) for value in metrics):
        return _unknown(cutoff, "location_required_metrics_unavailable")
    reasons = list(admission.reasons)
    structural_risk = None
    if structural_reference_price is not None or structural_reference_cutoff is not None:
        reference_cutoff = _cutoff(structural_reference_cutoff)
        if reference_cutoff is not None and reference_cutoff > cutoff:
            return _unknown(cutoff, "location_future_structural_reference")
        if structural_reference_price is None or reference_cutoff != cutoff:
            reasons.append("location_structural_reference_source_incomplete")
        elif (isinstance(structural_reference_price, bool)
              or not isinstance(structural_reference_price, Real)
              or not _finite_evidence(structural_reference_price)
              or structural_reference_price <= 0
              or structural_reference_price >= latest):
            return _unknown(cutoff, "location_structural_reference_invalid")
        else:
            structural_risk = float((latest - structural_reference_price) / latest)
    return EntryLocationReview(
        status="original_v5_gate_pass" if admission.qualified else "blocked",
        reasons=tuple(reasons), data_cutoff=cutoff.date().isoformat(),
        distance_to_breakout=distance,
        distance_to_ma20=calculated_stage.distance_ma20,
        distance_to_ma60=calculated_stage.distance_ma60,
        return_60=calculated_stage.return_60,
        return_120=calculated_stage.return_120,
        structural_risk_fraction=structural_risk,
    )
