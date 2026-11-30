"""The relative trigger on the demo plant: a drift in ``k_dis_PF`` must be caught.

The scenario is a short version of notebook 06. A plant runs with ``k_dis_PF`` 0.40,
drifts to 0.30 between days 8 and 10 and stays there. The twin starts calibrated
(0.40) and is checked once a day. The trigger must stay quiet before the drift,
fire within a few days after it, and the recalibration it starts must move the
twin towards 0.30.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pyadm1ode_calibration import MeasurementData, OnlineCalibrator
from pyadm1ode_calibration.calibration.methods.online import OnlineCalibrationTrigger, OnlineState

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "notebooks"))
pytest.importorskip("pyadm1")
from demo_plant import FEED, add_measurement_noise, advance, build_demo_plant, feed_frame  # noqa: E402

PARAMETER = "k_dis_PF"
MONITOR_DAYS, FIT_DAYS, DAYS = 2, 4, 18
TRUE_CORNERS = [(0, 0.40), (8, 0.40), (10, 0.30), (DAYS, 0.30)]
MIXES = [[30, 10, 0], [15, 10, 15], [22, 10, 8], [30, 5, 0]]


def true_value(day: float) -> float:
    corner_days, corner_values = zip(*TRUE_CORNERS)
    return float(np.interp(day, corner_days, corner_values))


@pytest.mark.slow
def test_relative_trigger_catches_the_drift_of_the_demo_plant():
    changes = []
    for day in range(1, DAYS, 2):
        changes += [(day, MIXES[(day // 2) % len(MIXES)]), (day + 0.5, FEED)]

    plant = build_demo_plant(days=30 + DAYS)
    twin = build_demo_plant(days=30 + DAYS)
    start = pd.Timestamp("2024-01-01")
    settle = feed_frame(30, start)
    advance(plant, settle, {PARAMETER: true_value(0)})
    advance(twin, settle, {PARAMETER: true_value(0)})
    start += pd.Timedelta(days=30)

    feed = feed_frame(DAYS, start, changes)
    chunks = []
    for first in range(0, len(feed), 6):
        chunk = feed.iloc[first : first + 6].reset_index(drop=True)
        chunks.append(advance(plant, chunk, {PARAMETER: true_value(first / 24)}))
    outputs = {name: np.concatenate([np.asarray(c[name], dtype=float) for c in chunks]) for name in chunks[0]}
    record = add_measurement_noise(feed, outputs, noise=0.02, rng=np.random.default_rng(10)).data

    def days(first: int, last: int) -> MeasurementData:
        return MeasurementData(record.iloc[first * 24 : last * 24].reset_index())

    trigger = OnlineCalibrationTrigger(mode="relative", reference_days=7.0, monitor_days=MONITOR_DAYS)
    state = OnlineState()
    current = {PARAMETER: true_value(0)}
    saved: dict[int, object] = {}
    checks: list[tuple[int, bool, float]] = []
    calibrated: list[tuple[int, float]] = []

    for day in range(DAYS):
        saved[day] = copy.deepcopy(twin)
        if day >= MONITOR_DAYS:
            # the trigger simulates the monitored window, so it gets the twin as it was at its start
            checker = OnlineCalibrator(
                copy.deepcopy(saved[day - MONITOR_DAYS]), verbose=False, time_varying_feed=True, trigger=trigger, state=state
            )
            should, _ = checker.should_recalibrate(days(0, day), ["Q_gas"], current)
            checks.append((day, should, state.current_deviation))
            if should and day >= FIT_DAYS:
                fitter = OnlineCalibrator(
                    copy.deepcopy(saved[day - FIT_DAYS]), verbose=False, time_varying_feed=True, trigger=trigger, state=state
                )
                result = fitter.calibrate(
                    days(day - FIT_DAYS, day),
                    parameters=[PARAMETER],
                    current_parameters=current,
                    objectives=["Q_gas"],
                    max_parameter_change=0.30,
                    max_iterations=15,
                    time_window=FIT_DAYS,
                    use_constraints=False,
                    trigger_reason="drift",
                )
                current = dict(result.parameters)
                calibrated.append((day, current[PARAMETER]))
                twin = copy.deepcopy(saved[day - FIT_DAYS])
                for past in range(day - FIT_DAYS, day):
                    saved[past] = copy.deepcopy(twin)
                    advance(twin, days(past, past + 1), current)
        advance(twin, days(day, day + 1), current)

    fired = [day for day, should, _ in checks if should]
    assert fired, f"never fired; checks: {checks}"
    assert fired[0] >= 10, f"fired before the drift was complete: {checks}"
    assert fired[0] <= 14, f"fired too late: {checks}"
    assert state.parameter_history[-1].trigger_reason == "drift"
    assert calibrated[0][1] < 0.36, f"recalibration did not move towards 0.30: {calibrated}"
    # once recalibrated, the reference starts over and nothing fires again within the record
    assert len(fired) == 1, f"fired more than once: {fired}"
