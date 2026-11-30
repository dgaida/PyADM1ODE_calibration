"""The relative drift trigger of :class:`OnlineCalibrator`.

The simulator is mocked: the model output is a constant ``100 * (1 - bias)`` while
the measurement is ``100`` plus unit noise. ``bias`` is the deviation the trigger
sees, so the tests set it to "well calibrated" (2 %) or "drifted" (10 %).
"""

from datetime import timedelta
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from pyadm1ode_calibration.calibration.core.result import CalibrationResult
from pyadm1ode_calibration.calibration.methods.online import OnlineCalibrationTrigger, OnlineCalibrator
from pyadm1ode_calibration.io.loaders.measurement_data import MeasurementData

START = pd.Timestamp("2024-01-01")
GOOD, DRIFTED = 0.02, 0.10


def data(days: float) -> MeasurementData:
    """Hourly measurements from ``START`` over ``days`` days, Q_ch4 around 100."""
    n = int(days * 24)
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"Q_ch4": 100.0 + rng.standard_normal(n)}, index=pd.date_range(START, periods=n, freq="1h"))
    return MeasurementData(frame)


@pytest.fixture
def plant():
    plant = MagicMock()
    comp = MagicMock()
    comp.component_type.value = "digester"
    plant.components = {"d1": comp}
    return plant


@pytest.fixture
def cal(plant):
    """A relative-mode calibrator whose model deviates by ``cal.bias`` from the measurement."""
    cal = OnlineCalibrator(plant, verbose=False)
    cal.trigger = OnlineCalibrationTrigger(
        mode="relative", reference_days=7.0, monitor_days=2.0, consecutive_violations=3, time_threshold=24.0
    )
    cal.bias = GOOD
    cal._get_current_parameters = lambda: {"k_dis": 0.5}

    def simulate(params, measurements):
        return {"Q_ch4": np.full(len(measurements.data), 100.0 * (1.0 - cal.bias))}

    cal.simulator = MagicMock()
    cal.simulator.simulate_with_parameters.side_effect = simulate
    return cal


def test_trigger_settings_are_validated():
    with pytest.raises(ValueError):
        OnlineCalibrationTrigger(mode="sometimes")
    with pytest.raises(ValueError):
        OnlineCalibrationTrigger(factor=0.5)
    with pytest.raises(ValueError):
        OnlineCalibrationTrigger(reference_days=0.0)


def test_reference_is_collected_first_and_then_frozen(cal):
    should, reason = cal.should_recalibrate(data(1.5), ["Q_ch4"])
    assert should is False
    assert "Collecting reference" in reason
    # the monitored window still reaches before the reference start: not a sample
    assert cal.state.reference_samples == []

    for days in (3, 4, 5, 6, 7):
        should, reason = cal.should_recalibrate(data(days), ["Q_ch4"])
        assert should is False
        assert "Collecting reference" in reason
    assert len(cal.state.reference_samples) == 5
    assert cal.state.reference_deviation is None

    should, reason = cal.should_recalibrate(data(8), ["Q_ch4"])
    assert should is False
    assert "within" in reason
    assert cal.state.reference_start == START.to_pydatetime()
    assert cal.state.reference_complete_at == (START + timedelta(days=8, hours=-1)).to_pydatetime()
    # 2 % offset plus unit noise on a level of 100
    assert cal.state.reference_deviation == pytest.approx(np.sqrt(0.02**2 + 1e-4), rel=0.1)
    assert cal.state.reference_spread < 0.005


def test_reference_without_samples_uses_the_first_check(cal):
    cal.should_recalibrate(data(9), ["Q_ch4"])
    assert cal.state.reference_deviation == pytest.approx(cal.state.current_deviation)
    assert cal.state.reference_spread == 0.0


def test_state_and_trigger_carry_over_to_a_new_calibrator(cal, plant):
    cal.should_recalibrate(data(8), ["Q_ch4"])
    other = OnlineCalibrator(plant, verbose=False, trigger=cal.trigger, state=cal.state)
    assert other.state is cal.state
    assert other.trigger.mode == "relative"
    assert other.state.reference_deviation is not None


def test_given_parameters_reach_the_simulator(cal):
    cal.should_recalibrate(data(3), ["Q_ch4"], current_parameters={"k_dis": 0.42})
    params, _ = cal.simulator.simulate_with_parameters.call_args[0]
    assert params == {"k_dis": 0.42}


def test_time_window_has_exactly_the_rows_of_the_last_days(cal):
    window = cal._extract_time_window(data(8), 2.0)
    assert len(window.data) == 48
    assert window.data.index[-1] == data(8).data.index[-1]


def test_stable_plant_never_triggers(cal):
    for days in (8, 9, 10, 14, 20):
        should, reason = cal.should_recalibrate(data(days), ["Q_ch4"])
        assert should is False, reason
    assert cal.state.consecutive_violations == 0
    assert len(cal.state.deviation_history) == 5


def test_sustained_drift_triggers_after_consecutive_violations(cal):
    cal.should_recalibrate(data(8), ["Q_ch4"])  # builds the reference
    cal.bias = DRIFTED
    outcomes = [cal.should_recalibrate(data(d), ["Q_ch4"]) for d in (9, 10, 11)]
    assert [s for s, _ in outcomes] == [False, False, True]
    assert "violation 1 of 3" in outcomes[0][1]
    assert "reference" in outcomes[2][1]
    assert cal.state.current_deviation == pytest.approx(0.10, rel=0.05)


def test_single_spike_does_not_trigger(cal):
    cal.should_recalibrate(data(8), ["Q_ch4"])
    cal.bias = DRIFTED
    assert cal.should_recalibrate(data(9), ["Q_ch4"])[0] is False
    cal.bias = GOOD
    assert cal.should_recalibrate(data(10), ["Q_ch4"])[0] is False
    assert cal.state.consecutive_violations == 0
    cal.bias = DRIFTED
    assert cal.should_recalibrate(data(11), ["Q_ch4"])[0] is False
    assert cal.state.consecutive_violations == 1


def test_too_soon_after_a_calibration(cal):
    cal.should_recalibrate(data(8), ["Q_ch4"])
    cal.state.last_calibration_time = (START + timedelta(days=8) - timedelta(hours=10)).to_pydatetime()
    cal.bias = DRIFTED
    should, reason = cal.should_recalibrate(data(8), ["Q_ch4"])
    assert should is False
    assert "Too soon" in reason


def test_failed_simulation_is_no_violation(cal):
    cal.should_recalibrate(data(8), ["Q_ch4"])
    cal.simulator.simulate_with_parameters.side_effect = RuntimeError("solver failed")
    should, reason = cal.should_recalibrate(data(9), ["Q_ch4"])
    assert should is False
    assert "could not be computed" in reason
    assert cal.state.consecutive_violations == 0


def test_calibrate_in_relative_mode_stamps_data_time_and_resets_reference(cal):
    cal.should_recalibrate(data(8), ["Q_ch4"])
    assert cal.state.reference_deviation is not None
    cal.validator = MagicMock()
    cal.validator.validate.return_value = {}
    cal.calibrate(data(10), parameters=["k_dis"], current_parameters={"k_dis": 0.5}, max_iterations=1, time_window=2)
    end = (START + timedelta(days=10) - timedelta(hours=1)).to_pydatetime()
    assert cal.state.last_calibration_time == end
    assert cal.state.reference_start == end
    assert cal.state.reference_deviation is None


def _stub_calibrate(cal, success: bool, new_value: float):
    """Replace ``calibrate`` by a stub that behaves like the real one towards the state."""

    def calibrate(measurements, parameters=None, current_parameters=None, objectives=None, trigger_reason=None, **kw):
        now = cal._now(measurements)
        cal.state.last_calibration_time = now
        cal.state.reset_reference(now)
        cal.state.parameter_history.append(MagicMock(trigger_reason=trigger_reason, success=success))
        return CalibrationResult(
            success=success,
            parameters={"k_dis": new_value},
            initial_parameters=current_parameters or {},
            objective_value=0.0,
            n_iterations=1,
            execution_time=0.0,
            method="stub",
            message="stub",
        )

    cal.calibrate = calibrate


def _trigger(cal):
    cal.should_recalibrate(data(8), ["Q_ch4"])
    cal.bias = DRIFTED
    for d in (9, 10):
        cal.should_recalibrate(data(d), ["Q_ch4"])


def test_check_and_calibrate_returns_none_when_quiet(cal):
    assert cal.check_and_calibrate(data(8), parameters=["k_dis"], objectives=["Q_ch4"]) is None


def test_check_and_calibrate_applies_an_improving_result(cal, plant):
    _trigger(cal)

    def simulate(params, measurements):
        bias = DRIFTED if params["k_dis"] == 0.5 else 0.01
        return {"Q_ch4": np.full(len(measurements.data), 100.0 * (1.0 - bias))}

    cal.simulator.simulate_with_parameters.side_effect = simulate
    _stub_calibrate(cal, success=True, new_value=0.6)

    result = cal.check_and_calibrate(data(11), parameters=["k_dis"], objectives=["Q_ch4"], time_window=2)
    assert result is not None and result.success
    assert result.validation_metrics["deviation_before"] == pytest.approx(0.10, rel=0.05)
    assert result.validation_metrics["deviation_after"] < 0.02
    plant.components["d1"].apply_calibration_parameters.assert_called_once_with({"k_dis": 0.6})
    assert cal.state.parameter_history[-1].trigger_reason == "drift"
    # the reference starts over from the end of the data
    assert cal.state.reference_deviation is None
    assert cal.state.reference_start == (START + timedelta(days=11) - timedelta(hours=1)).to_pydatetime()


def test_check_and_calibrate_rejects_without_improvement(cal, plant):
    _trigger(cal)
    saved_reference = cal.state.reference_deviation
    _stub_calibrate(cal, success=True, new_value=0.6)  # the model output does not depend on k_dis

    result = cal.check_and_calibrate(data(11), parameters=["k_dis"], objectives=["Q_ch4"], time_window=2)
    assert result is not None and not result.success
    assert result.message.startswith("Rejected")
    plant.components["d1"].apply_calibration_parameters.assert_not_called()
    assert cal.state.parameter_history[-1].success is False
    # the plant keeps its parameters, so the old reference is kept too
    assert cal.state.reference_deviation == saved_reference
    assert cal.state.reference_start == START.to_pydatetime()
    # but the attempt counts for the minimum spacing
    assert "Too soon" in cal.should_recalibrate(data(11), ["Q_ch4"])[1]


def test_check_and_calibrate_without_improvement_requirement(cal, plant):
    _trigger(cal)
    _stub_calibrate(cal, success=True, new_value=0.6)
    result = cal.check_and_calibrate(
        data(11), parameters=["k_dis"], objectives=["Q_ch4"], time_window=2, require_improvement=False
    )
    assert result is not None and result.success
    plant.components["d1"].apply_calibration_parameters.assert_called_once()


def test_fixed_mode_is_untouched(plant):
    cal = OnlineCalibrator(plant, verbose=False)
    assert cal.trigger.mode == "fixed"
    cal.simulator = MagicMock()
    cal.simulator.simulate_with_parameters.return_value = {"Q_ch4": np.zeros(24 * 8)}
    cal._get_current_parameters = lambda: {"k_dis": 0.5}
    cal.trigger.variance_threshold = 0.001
    cal.trigger.consecutive_violations = 1
    should, reason = cal.should_recalibrate(data(8), ["Q_ch4"])
    assert should is True
    assert "Variance" in reason
    assert cal.state.reference_start is None
