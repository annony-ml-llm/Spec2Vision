from __future__ import annotations

from research.analysis.rate_intervals import (
    aggregate_boolean_rate,
    format_rate_with_interval,
)


def test_aggregate_boolean_rate_handles_zero_successes() -> None:
    rate = aggregate_boolean_rate([{"x": False}] * 20, "x")

    assert rate["known"] == 20
    assert rate["true"] == 0
    assert rate["false"] == 20
    assert rate["ci_method"] == "wilson"
    assert rate["ci_low_pct"] == 0.0
    assert rate["ci_high_pct"] == 16.1


def test_aggregate_boolean_rate_handles_all_successes() -> None:
    rate = aggregate_boolean_rate([{"x": True}] * 20, "x")

    assert rate["known"] == 20
    assert rate["true"] == 20
    assert rate["false"] == 0
    assert rate["ci_low_pct"] == 83.9
    assert rate["ci_high_pct"] == 100.0


def test_aggregate_boolean_rate_handles_mid_range_counts() -> None:
    rate = aggregate_boolean_rate(
        [{"x": value} for value in ([True] * 15) + ([False] * 5)],
        "x",
    )

    assert rate["known"] == 20
    assert rate["true"] == 15
    assert rate["false"] == 5
    assert rate["rate_pct"] == 75.0
    assert rate["ci_low_pct"] == 53.1
    assert rate["ci_high_pct"] == 88.8
    assert format_rate_with_interval(rate) == "15/20 (75.0%, 95% CI [53.1, 88.8])"


def test_aggregate_boolean_rate_handles_unknown_metric() -> None:
    rate = aggregate_boolean_rate([{"other": True}, {"other": False}], "x")

    assert rate["known"] == 0
    assert rate["true"] == 0
    assert rate["false"] == 0
    assert rate["ci_low_pct"] is None
    assert rate["ci_high_pct"] is None
    assert format_rate_with_interval(rate) == "n/a"
