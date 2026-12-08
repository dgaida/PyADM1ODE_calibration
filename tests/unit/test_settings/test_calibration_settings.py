"""Calibration settings: validation, reading them from a calibrator and applying them.

The simulator is mocked as in ``test_online_relative_trigger.py``: the model
output is constant, so a calibration runs in milliseconds.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from pyadm1ode_calibration.calibration import Calibrator, InitialCalibrator, OnlineCalibrator
from pyadm1ode_calibration.calibration.core.result import CalibrationResult
from pyadm1ode_calibration.calibration.core.simulator import AVAILABLE_CHANNELS
from pyadm1ode_calibration.calibration.methods.online import OnlineCalibrationTrigger
from pyadm1ode_calibration.calibration.optimization.optimizer import OPTIMIZER_ALIASES, OPTIMIZERS, create_optimizer
from pyadm1ode_calibration.calibration.parameter_bounds import BoundType, ParameterBounds, create_default_bounds
from pyadm1ode_calibration.io.loaders.measurement_data import MeasurementData
from pyadm1ode_calibration.settings import (
    BoundCalibrator,
    BoundSettings,
    CalibrationSettings,
    InitialCalibrationSettings,
    InMemorySettingsStore,
    OnlineCalibrationSettings,
    SettingsService,
    SettingsValidationError,
    TriggerSettings,
    apply_settings,
    available_channels,
    available_optimizers,
    bounds_from_manager,
    bounds_to_manager,
    describe_optimizer,
    read_settings,
)

START = pd.Timestamp("2024-01-01")


def data(days: float) -> MeasurementData:
    """Hourly Q_ch4 and pH from ``START`` over ``days`` days."""
    n = int(days * 24)
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {"Q_ch4": 100.0 + rng.standard_normal(n), "pH": 7.0 + 0.01 * rng.standard_normal(n)},
        index=pd.date_range(START, periods=n, freq="1h"),
    )
    return MeasurementData(frame)


@pytest.fixture
def plant():
    plant = MagicMock()
    comp = MagicMock()
    comp.component_type.value = "digester"
    plant.components = {"d1": comp}
    return plant


def mock_simulation(cal) -> None:
    """Replace simulator and validator by stubs whose output does not depend on the parameters."""

    def simulate(params, measurements, *args, **kwargs):
        n = len(measurements.data)
        return {"Q_ch4": np.full(n, 100.0), "pH": np.full(n, 7.0)}

    cal.simulator = MagicMock()
    cal.simulator.simulate_with_parameters.side_effect = simulate
    cal.validator = MagicMock()
    cal.validator.validate.return_value = {}
    cal._get_current_parameters = lambda: {"k_dis": 0.5}


@pytest.fixture
def online(plant) -> OnlineCalibrator:
    cal = OnlineCalibrator(plant, verbose=False)
    mock_simulation(cal)
    return cal


@pytest.fixture
def initial(plant) -> InitialCalibrator:
    cal = InitialCalibrator(plant, verbose=False)
    mock_simulation(cal)
    return cal


# ----------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------
class TestValidation:
    def test_defaults_match_the_calibrators(self):
        settings = CalibrationSettings()
        assert settings.initial.method == "differential_evolution"
        assert settings.initial.objectives == ["Q_ch4"]
        assert settings.initial.use_constraints is False
        assert settings.online.method == "nelder_mead"
        assert settings.online.objectives == ["Q_ch4", "pH"]
        assert settings.online.use_constraints is True
        assert settings.online.time_window == 7.0
        assert settings.trigger == TriggerSettings.from_trigger(OnlineCalibrationTrigger())
        assert set(settings.bounds) == set(create_default_bounds().bounds)

    def test_document_round_trip(self):
        settings = CalibrationSettings.from_document(
            {"initial": {"parameters": ["k_dis"], "bounds": {"k_dis": [0.2, 0.8]}}, "trigger": {"mode": "relative"}}
        )
        assert CalibrationSettings.from_document(settings.to_document()) == settings
        assert "bounds" in settings.describe()["properties"]

    def test_unknown_field_is_rejected(self):
        with pytest.raises(SettingsValidationError, match="residual_threshold"):
            CalibrationSettings.from_document({"trigger": {"residual_threshold": 1.0}})

    @pytest.mark.parametrize(
        ("patch", "message"),
        [
            ({"initial": {"objectives": ["nope"]}}, "unknown channel"),
            ({"initial": {"objectives": []}}, "at least 1"),
            ({"initial": {"objectives": ["Q_ch4"], "weights": {"pH": 1.0}}}, "not objectives"),
            ({"initial": {"weights": {"Q_ch4": -1.0}}}, "negative"),
            ({"initial": {"method": "simplex"}}, "Unknown optimization method"),
            ({"initial": {"parameters": ["k_dis", "k_dis"]}}, "twice"),
            ({"initial": {"parameters": ["not_a_parameter"]}}, "no entry in bounds"),
            ({"initial": {"parameters": ["k_dis"], "bounds": {"k_dis": [0.8, 0.2]}}}, "lower < upper"),
            ({"initial": {"parameters": ["k_dis"], "bounds": {"Y_su": [0.1, 0.2]}}}, "not in parameters"),
            ({"initial": {"validation_split": 0.95}}, "less than or equal to 0.9"),
            ({"initial": {"error_metric": "sse"}}, "error_metric"),
            ({"online": {"max_parameter_change": 0.0}}, "greater than 0"),
            ({"online": {"time_window": -1}}, "greater than 0"),
            ({"online": {"max_iterations": 0}}, "greater than or equal to 1"),
            ({"trigger": {"mode": "sometimes"}}, "mode"),
            ({"trigger": {"variance_threshold": 0.0}}, "greater than 0"),
            ({"trigger": {"time_threshold": -1.0}}, "greater than or equal to 0"),
            ({"trigger": {"consecutive_violations": 0}}, "greater than or equal to 1"),
            ({"trigger": {"reference_days": 0.0}}, "greater than 0"),
            ({"trigger": {"monitor_days": 0.0}}, "greater than 0"),
            ({"trigger": {"factor": 0.9}}, "greater than or equal to 1"),
            ({"trigger": {"z": -0.1}}, "greater than or equal to 0"),
            ({"bounds": {"k_dis": {"lower": 1.0, "upper": 2.0, "default": 3.0}}}, "lower <= default <= upper"),
            ({"bounds": {"k_dis": {"lower": 1.0, "upper": 2.0, "default": 1.5, "bound_type": "loose"}}}, "bound_type"),
        ],
    )
    def test_invalid_values_are_rejected(self, patch, message):
        with pytest.raises(SettingsValidationError, match=message):
            CalibrationSettings.from_document(patch)

    def test_storage_channels_are_accepted(self):
        settings = InitialCalibrationSettings(objectives=["Q_gas", "stored_primary"], weights={"Q_gas": 2.0})
        assert settings.weights == {"Q_gas": 2.0}

    def test_every_channel_is_accepted(self):
        assert available_channels() == list(AVAILABLE_CHANNELS)
        OnlineCalibrationSettings(objectives=available_channels())


class TestOptimizerOptions:
    def test_every_optimizer_and_alias_is_accepted(self):
        for name in [*OPTIMIZERS, *OPTIMIZER_ALIASES]:
            InitialCalibrationSettings(method=name)

    def test_known_option_is_accepted(self):
        settings = OnlineCalibrationSettings(method="nm", optimizer_options={"adaptive": False, "max_evaluations": 40})
        assert settings.optimizer_options["max_evaluations"] == 40

    def test_unknown_option_fails_at_validation_time(self):
        with pytest.raises(SettingsValidationError, match="popsize.*Extra inputs"):
            CalibrationSettings.from_document({"online": {"optimizer_options": {"popsize": 3}}})

    def test_wrong_type_fails_at_validation_time(self):
        with pytest.raises(SettingsValidationError, match="init_sigma"):
            InitialCalibrationSettings.from_document({"optimizer_options": {"init_sigma": "wide"}})

    def test_describe_optimizer(self):
        description = describe_optimizer("de")
        assert description["name"] == "differential_evolution"
        assert description["description"].startswith("Differential Evolution")
        properties = description["parameters"]["properties"]
        assert set(properties) >= {"population_size", "strategy", "init_sigma", "polish"}
        assert "initial guess" in properties["init_sigma"]["description"]
        for excluded in ("bounds", "max_iterations", "tolerance", "verbose", "jac"):
            assert excluded not in properties
        assert "jac" not in describe_optimizer("lbfgsb")["parameters"]["properties"]

    def test_available_optimizers(self):
        listed = available_optimizers()
        assert set(listed) == set(OPTIMIZERS)
        assert all(text for text in listed.values())
        with pytest.raises(ValueError, match="Unknown optimization method"):
            describe_optimizer("simplex")

    def test_aliases_keep_working(self):
        assert type(create_optimizer("nm", {"x": (0, 1)})) is type(create_optimizer("Nelder-Mead", {"x": (0, 1)}))
        assert type(create_optimizer("de", {"x": (0, 1)})) is OPTIMIZERS["differential_evolution"]

    def test_patch_that_switches_the_optimizer_drops_its_options(self):
        service = SettingsService(
            InMemorySettingsStore(CalibrationSettings),
            initial=CalibrationSettings.from_document({"online": {"method": "nm", "optimizer_options": {"adaptive": False}}}),
        )
        version = service.apply({"online": {"method": "powell"}}, author="t", reason="switch")
        assert version.settings.online.optimizer_options == {}
        version = service.apply(
            {"online": {"method": "nelder_mead", "optimizer_options": {"adaptive": True}}}, author="t", reason="back"
        )
        assert version.settings.online.optimizer_options == {"adaptive": True}


# ----------------------------------------------------------------------
# Bounds
# ----------------------------------------------------------------------
class TestBounds:
    def test_round_trip_through_the_manager(self):
        manager = create_default_bounds()
        manager.add_bound("k_test", 0.0, 2.0, 1.0, BoundType.SOFT, penalty_weight=3.0, description="d", unit="u")
        settings = bounds_from_manager(manager)
        assert settings["k_test"] == BoundSettings(
            lower=0.0, upper=2.0, default=1.0, bound_type="soft", penalty_weight=3.0, description="d", unit="u"
        )
        rebuilt = bounds_to_manager(settings)
        assert isinstance(rebuilt, ParameterBounds)
        assert rebuilt.bounds == manager.bounds
        assert rebuilt.bounds["k_dis"].bound_type is BoundType.SOFT

    def test_apply_replaces_the_bounds_in_place(self):
        manager = create_default_bounds()
        bounds_to_manager({"k_dis": BoundSettings(lower=0.2, upper=0.8, default=0.4)}, manager)
        assert list(manager.bounds) == ["k_dis"]
        assert manager.get_bounds_tuple("k_dis") == (0.2, 0.8)


# ----------------------------------------------------------------------
# Trigger
# ----------------------------------------------------------------------
class TestTrigger:
    def test_dataclass_checks_the_same_fields(self):
        for bad in (
            {"variance_threshold": 0.0},
            {"time_threshold": -1.0},
            {"consecutive_violations": 0},
            {"mode": "x"},
            {"reference_days": 0.0},
            {"factor": 0.5},
            {"z": -1.0},
        ):
            with pytest.raises(ValueError):
                OnlineCalibrationTrigger(**bad)
        assert not hasattr(OnlineCalibrationTrigger(), "residual_threshold")

    def test_conversion_both_ways(self):
        trigger = OnlineCalibrationTrigger(mode="relative", reference_days=3.0, factor=2.0)
        settings = TriggerSettings.from_trigger(trigger)
        assert settings.to_trigger() == trigger
        other = OnlineCalibrationTrigger()
        settings.apply_to(other)
        assert other == trigger


# ----------------------------------------------------------------------
# Reading and applying
# ----------------------------------------------------------------------
class TestReadApply:
    def test_fresh_calibrators_read_the_defaults(self, plant):
        assert read_settings(OnlineCalibrator(plant, verbose=False)) == CalibrationSettings()
        assert read_settings(InitialCalibrator(plant, verbose=False)) == CalibrationSettings()
        assert read_settings(Calibrator(plant, verbose=False)) == CalibrationSettings()
        with pytest.raises(TypeError):
            read_settings(plant)

    def test_online_round_trip(self, online):
        changed = CalibrationSettings.from_document(
            {
                "online": {"parameters": ["k_dis"], "max_iterations": 7, "method": "powell", "time_window": 1.0},
                "trigger": {"mode": "relative", "reference_days": 3.0},
                "bounds": {"k_dis": {"lower": 0.2, "upper": 0.8, "default": 0.5}},
            }
        )
        trigger_before = online.trigger
        apply_settings(online, changed)
        assert online.trigger is trigger_before and online.trigger.mode == "relative"
        assert list(online.parameter_bounds.bounds) == ["k_dis"]
        assert read_settings(online) == changed

    def test_calibrate_follows_the_settings(self, online):
        apply_settings(
            online,
            CalibrationSettings.from_document(
                {"online": {"parameters": ["k_dis"], "max_iterations": 3, "time_window": 1.0, "objectives": ["Q_ch4"]}}
            ),
        )
        result = online.calibrate(data(2), current_parameters={"k_dis": 0.5})
        assert result.success is not None
        assert result.method == "nelder_mead"
        assert result.settings["online"]["parameters"] == ["k_dis"]
        assert result.settings["online"]["max_iterations"] == 3
        assert result.settings["online"]["time_window"] == 1.0
        assert result.settings["trigger"]["mode"] == "fixed"
        assert online.state.parameter_history[-1].parameters.keys() == {"k_dis"}

    def test_explicit_arguments_win(self, online):
        apply_settings(online, CalibrationSettings.from_document({"online": {"parameters": ["k_dis"], "max_iterations": 3}}))
        result = online.calibrate(data(2), current_parameters={"k_dis": 0.5}, method="powell", time_window=1, max_iterations=2)
        assert result.method == "powell"
        assert result.settings["online"]["max_iterations"] == 2

    def test_stored_options_are_dropped_for_another_optimizer(self, online):
        apply_settings(
            online,
            CalibrationSettings.from_document(
                {"online": {"parameters": ["k_dis"], "max_iterations": 2, "optimizer_options": {"adaptive": False}}}
            ),
        )
        result = online.calibrate(data(2), current_parameters={"k_dis": 0.5}, time_window=1, method="powell")
        assert result.settings["online"]["optimizer_options"] == {}
        result = online.calibrate(data(2), current_parameters={"k_dis": 0.5}, time_window=1, max_evaluations=5)
        assert result.settings["online"]["optimizer_options"] == {"adaptive": False, "max_evaluations": 5}

    def test_check_and_calibrate_uses_the_settings(self, online):
        apply_settings(
            online,
            CalibrationSettings.from_document(
                {
                    "online": {"parameters": ["k_dis"], "objectives": ["Q_ch4"], "time_window": 1.0},
                    "trigger": {"enabled": False},
                }
            ),
        )
        assert online.check_and_calibrate(data(2)) is None  # disabled trigger, settings supplied the objectives
        online.should_recalibrate = lambda *args, **kwargs: (True, "forced")
        result = online.check_and_calibrate(data(2), current_parameters={"k_dis": 0.5}, max_iterations=2)
        assert result is not None
        assert result.settings["online"]["objectives"] == ["Q_ch4"]

    def test_initial_calibrate_follows_the_settings(self, initial):
        apply_settings(
            initial,
            CalibrationSettings.from_document(
                {
                    "initial": {
                        "parameters": ["k_dis"],
                        "method": "nm",
                        "max_iterations": 2,
                        "sensitivity_analysis": False,
                        "error_metric": "mae",
                        "normalize": False,
                        "optimizer_options": {"adaptive": False},
                    }
                }
            ),
        )
        result = initial.calibrate(data(1))
        assert result.method == "nm"
        document = result.settings["initial"]
        assert document["parameters"] == ["k_dis"]
        assert document["error_metric"] == "mae" and document["normalize"] is False
        assert document["optimizer_options"] == {"adaptive": False}
        assert initial.parameter_bounds.get_bounds_tuple("k_dis") == (0.1, 1.0)

    def test_initial_without_parameters_is_an_error(self, initial):
        with pytest.raises(ValueError, match="No parameters"):
            initial.calibrate(data(1))

    def test_initial_calibrate_without_settings_is_unchanged(self, initial):
        result = initial.calibrate(data(1), parameters=["k_dis"], method="nm", max_iterations=1, sensitivity_analysis=False)
        document = result.settings["initial"]
        assert document["objectives"] == ["Q_ch4"]
        assert document["validation_split"] == 0.2
        assert document["error_metric"] == "rmse" and document["normalize"] is True

    def test_facade_forwards_everything(self, plant):
        trigger = OnlineCalibrationTrigger(mode="relative")
        bounds = create_default_bounds()
        settings = CalibrationSettings.from_document({"trigger": {"factor": 2.0}, "online": {"max_iterations": 9}})
        facade = Calibrator(
            plant, verbose=False, trigger=trigger, parameter_bounds=bounds, time_varying_feed=True, settings=settings
        )
        assert facade.trigger is trigger
        assert facade.trigger.mode == "fixed" and facade.trigger.factor == 2.0  # the settings win
        assert facade.initial_calibrator.parameter_bounds is bounds
        assert facade.online_calibrator.parameter_bounds is bounds
        assert facade.initial_calibrator.time_varying_feed is True
        assert facade.online_calibrator.settings.max_iterations == 9
        assert read_settings(facade) == settings
        assert facade.settings is settings


# ----------------------------------------------------------------------
# Service and bound calibrator
# ----------------------------------------------------------------------
class TestService:
    def test_apply_and_rollback(self, online):
        service = SettingsService(InMemorySettingsStore(CalibrationSettings), initial=read_settings(online))
        version = service.apply({"trigger": {"mode": "relative", "factor": 2.0}}, author="t", reason="learn")
        assert version.version == 2
        assert [str(c) for c in service.diff(1)] == ["trigger.factor: 1.5 -> 2.0", "trigger.mode: 'fixed' -> 'relative'"]
        with pytest.raises(SettingsValidationError, match="factor"):
            service.apply({"trigger": {"factor": 0.5}}, author="t", reason="bad")
        rolled = service.rollback(1, author="t", reason="back")
        assert rolled.version == 3 and rolled.kind == "rollback"
        assert service.settings == CalibrationSettings()

    def test_bound_calibrator_syncs_before_every_run(self, online):
        service = SettingsService(InMemorySettingsStore(CalibrationSettings), initial=read_settings(online))
        bound = BoundCalibrator(online, service)
        service.apply(
            {"online": {"parameters": ["k_dis"], "max_iterations": 2, "time_window": 1.0}, "trigger": {"factor": 2.0}},
            author="t",
            reason="r",
        )
        result = bound.calibrate(data(2), current_parameters={"k_dis": 0.5})
        assert bound.versions_used == [2]
        assert online.trigger.factor == 2.0
        assert result.settings["online"]["max_iterations"] == 2
        assert bound.trigger is online.trigger  # other attributes pass through
        service.rollback(1, author="t", reason="back")
        bound.calibrate(data(2), parameters=["k_dis"], current_parameters={"k_dis": 0.5}, time_window=1, max_iterations=1)
        assert bound.versions_used == [2, 3]
        assert online.trigger.factor == 1.5


# ----------------------------------------------------------------------
# Result
# ----------------------------------------------------------------------
class TestResultSettings:
    def test_round_trip_through_dict_and_json(self, tmp_path):
        document = {"online": OnlineCalibrationSettings().to_document(), "trigger": TriggerSettings().to_document()}
        result = CalibrationResult(True, {"k_dis": 0.6}, {"k_dis": 0.5}, 0.1, 3, 0.5, "nm", "ok", settings=document)
        assert CalibrationResult.from_dict(result.to_dict()).settings == document
        path = tmp_path / "result.json"
        result.to_json(str(path))
        loaded = CalibrationResult.from_json(str(path))
        assert loaded.settings == document
        assert OnlineCalibrationSettings.from_document(loaded.settings["online"]) == OnlineCalibrationSettings()

    def test_old_files_load_without_settings(self, tmp_path):
        result = CalibrationResult(True, {}, {}, 0.0, 0, 0.0, "m", "msg")
        document = result.to_dict()
        del document["settings"]
        path = tmp_path / "old.json"
        path.write_text(json.dumps(document))
        assert CalibrationResult.from_json(str(path)).settings is None
