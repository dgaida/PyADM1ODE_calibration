"""Online calibration module."""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from pyadm1ode_calibration.io.loaders.measurement_data import MeasurementData
from pyadm1ode_calibration.settings.models import (
    OnlineCalibrationSettings,
    TriggerSettings,
    merged_optimizer_options,
    resolve_settings,
    run_document,
)

from ..core.base_calibrator import BaseCalibrator
from ..core.result import CalibrationResult
from ..optimization import MultiObjectiveFunction, ParameterConstraints, create_optimizer
from ..parameter_bounds import ParameterBounds, create_default_bounds
from ..validation import CalibrationValidator


def _to_datetime(stamp: Any) -> datetime:
    """Convert a pandas or numpy timestamp to ``datetime``.

    Args:
        stamp: A ``pd.Timestamp``, ``np.datetime64`` or ``datetime``.

    Returns:
        datetime: The same instant as a plain ``datetime``.
    """
    return pd.Timestamp(stamp).to_pydatetime()


@dataclass
class OnlineCalibrationTrigger:
    """
    Trigger conditions for online re-calibration.

    Defines the criteria that must be met for the online calibrator to
    automatically start a new optimization process. Two modes exist:

    * ``"fixed"``: the prediction variance is compared with the fixed
      ``variance_threshold``.
    * ``"relative"``: the deviation between model and measurement over the last
      ``monitor_days`` is compared with the same quantity measured right after
      the last calibration. The checks within the first ``reference_days`` after
      a calibration form the reference (mean and scatter of their deviations);
      afterwards the deviation must stay below
      ``max(factor * reference, reference + z * spread)``. No absolute value is
      needed. The plant handed to the calibrator must be in the state it had at
      the start of the monitored window, as the simulation starts from it.

    Attributes:
        variance_threshold (float): Trigger when prediction variance exceeds this value (0-1).
        time_threshold (float): Minimum time between calibrations in hours.
        consecutive_violations (int): Number of consecutive threshold violations required.
        enabled (bool): Whether automatic triggering is enabled.
        mode (str): ``"fixed"`` or ``"relative"``.
        reference_days (float): Days after a calibration that form the reference (relative mode).
        monitor_days (float): Length of the window whose deviation is checked (relative mode).
        factor (float): The deviation may grow to this multiple of the reference (relative mode).
        z (float): Or to ``z`` reference spreads above the reference, whichever is larger.
    """

    variance_threshold: float = 0.15
    time_threshold: float = 24.0
    consecutive_violations: int = 3
    enabled: bool = True
    mode: str = "fixed"
    reference_days: float = 7.0
    monitor_days: float = 2.0
    factor: float = 1.5
    z: float = 3.0

    def __post_init__(self) -> None:
        if self.mode not in ("fixed", "relative"):
            raise ValueError(f"Unknown trigger mode '{self.mode}'; use 'fixed' or 'relative'.")
        if self.variance_threshold <= 0.0:
            raise ValueError(f"variance_threshold must be positive, got {self.variance_threshold}.")
        if self.time_threshold < 0.0:
            raise ValueError(f"time_threshold must not be negative, got {self.time_threshold}.")
        if self.consecutive_violations < 1:
            raise ValueError(f"consecutive_violations must be at least 1, got {self.consecutive_violations}.")
        if self.reference_days <= 0.0 or self.monitor_days <= 0.0:
            raise ValueError("reference_days and monitor_days must be positive.")
        if self.factor < 1.0:
            raise ValueError(f"factor must be at least 1.0, got {self.factor}.")
        if self.z < 0.0:
            raise ValueError(f"z must not be negative, got {self.z}.")


@dataclass
class ParameterChangeHistory:
    """
    History of parameter changes during online operation.

    Stores a snapshot of a single online calibration event.

    Attributes:
        timestamp (datetime): When the calibration occurred.
        parameters (Dict[str, float]): The new calibrated parameter values.
        trigger_reason (str): Why the calibration was triggered (e.g., 'variance').
        objective_value (float): The final value of the objective function.
        variance (float): The prediction variance at the time of trigger.
        success (bool): Whether the optimization was successful.
        reference_deviation (Optional[float]): Reference deviation of the relative trigger, if any.
        current_deviation (Optional[float]): Deviation that triggered the calibration, if any.
    """

    timestamp: datetime
    parameters: dict[str, float]
    trigger_reason: str
    objective_value: float
    variance: float
    success: bool
    reference_deviation: float | None = None
    current_deviation: float | None = None


@dataclass
class OnlineState:
    """
    Online calibrator state tracking.

    Maintains the current status and history of the online calibration process.

    Attributes:
        last_calibration_time (Optional[datetime]): Timestamp of the last successful calibration.
        consecutive_violations (int): Count of current consecutive threshold violations.
        current_variance (float): Most recently calculated prediction variance.
        parameter_history (List[ParameterChangeHistory]): Log of past parameter updates.
        total_calibrations (int): Total number of calibrations performed.
        reference_start (Optional[datetime]): Start of the reference period (relative trigger).
        reference_samples (List[float]): Deviations of the checks within the reference period.
        reference_deviation (Optional[float]): Mean of the reference samples, once the period is over.
        reference_spread (Optional[float]): Scatter of the reference samples.
        reference_complete_at (Optional[datetime]): When the reference period was closed.
        current_deviation (float): Most recently calculated deviation (relative trigger).
        deviation_history (List[Tuple[datetime, float]]): Deviation per check, for plots and logs.
    """

    last_calibration_time: datetime | None = None
    consecutive_violations: int = 0
    current_variance: float = 0.0
    parameter_history: list[ParameterChangeHistory] = field(default_factory=list)
    total_calibrations: int = 0
    reference_start: datetime | None = None
    reference_samples: list[float] = field(default_factory=list)
    reference_deviation: float | None = None
    reference_spread: float | None = None
    reference_complete_at: datetime | None = None
    current_deviation: float = 0.0
    deviation_history: list[tuple[datetime, float]] = field(default_factory=list)

    def reset_reference(self, at: datetime) -> None:
        """Forget the reference and start collecting a new one from ``at``.

        Args:
            at: Start of the new reference period, usually the end of the data a
                calibration was fitted on.
        """
        self.reference_start = at
        self.reference_samples = []
        self.reference_deviation = None
        self.reference_spread = None
        self.reference_complete_at = None
        self.consecutive_violations = 0

    def reference_snapshot(self) -> tuple[Any, ...]:
        """The reference as a tuple, to restore it after a rejected calibration."""
        return (
            self.reference_start,
            list(self.reference_samples),
            self.reference_deviation,
            self.reference_spread,
            self.reference_complete_at,
        )

    def restore_reference(self, snapshot: tuple[Any, ...]) -> None:
        """Put back a reference taken with :meth:`reference_snapshot`.

        Args:
            snapshot: The tuple :meth:`reference_snapshot` returned.
        """
        (
            self.reference_start,
            self.reference_samples,
            self.reference_deviation,
            self.reference_spread,
            self.reference_complete_at,
        ) = snapshot


class OnlineCalibrator(BaseCalibrator):
    """
    Online calibrator for real-time parameter adjustment.

    Performs fast, bounded re-calibration when model predictions deviate from
    measurements. It is optimized for speed and stability, ensuring that
    parameters do not drift too far from their physical meanings.

    Args:
        plant (Any): The PyADM1ODE plant model to calibrate.
        verbose (bool): Whether to enable verbose logging. Defaults to True.
        parameter_bounds (Optional[ParameterBounds]): Custom parameter bounds manager.
        time_varying_feed (bool): Apply the feed hour by hour instead of its mean.
        trigger (Optional[OnlineCalibrationTrigger]): Trigger settings; defaults to the fixed mode.
        state (Optional[OnlineState]): A state to continue from, so a replay that
            rebuilds the calibrator on a saved plant state keeps its reference.

    Attributes:
        settings (Optional[OnlineCalibrationSettings]): Settings applied with
            :func:`~pyadm1ode_calibration.settings.apply_settings`; they are the
            defaults of every :meth:`calibrate` and :meth:`check_and_calibrate`
            argument that is not given. ``None`` means the built-in defaults.
    """

    def __init__(
        self,
        plant: Any,
        verbose: bool = True,
        parameter_bounds: ParameterBounds | None = None,
        time_varying_feed: bool = False,
        trigger: OnlineCalibrationTrigger | None = None,
        state: OnlineState | None = None,
    ):
        super().__init__(plant, verbose, time_varying_feed=time_varying_feed)
        self.parameter_bounds: ParameterBounds = parameter_bounds or create_default_bounds()
        self.validator: CalibrationValidator = CalibrationValidator(plant, verbose=False, time_varying_feed=time_varying_feed)
        self.trigger: OnlineCalibrationTrigger = trigger or OnlineCalibrationTrigger()
        self.state: OnlineState = state or OnlineState()
        self.settings: OnlineCalibrationSettings | None = None

    def calibrate(
        self,
        measurements: MeasurementData,
        parameters: list[str] | None = None,
        current_parameters: dict[str, float] | None = None,
        variance_threshold: float = 0.15,
        max_parameter_change: float | None = None,
        time_window: float | None = None,
        method: str | None = None,
        max_iterations: int | None = None,
        objectives: list[str] | None = None,
        weights: dict[str, float] | None = None,
        use_constraints: bool | None = None,
        trigger_reason: str | None = None,
        error_metric: str | None = None,
        normalize: bool | None = None,
        **kwargs: Any,
    ) -> CalibrationResult:
        """
        Perform online re-calibration with bounded parameter adjustments.

        In the relative trigger mode the calibration time is taken from the end
        of the data, not from the wall clock, and the reference of the trigger is
        reset: the days after this calibration form the new reference.

        Every argument that is ``None`` is taken from :attr:`settings`, or from the
        defaults of :class:`~pyadm1ode_calibration.settings.OnlineCalibrationSettings`
        when no settings were applied; those defaults are named below.

        Args:
            measurements (MeasurementData): Recent measurement data window.
            parameters (Optional[List[str]]): Parameters to adjust. If None and the
                settings name none, uses history.
            current_parameters (Optional[Dict[str, float]]): Current values. If None, gets from plant.
            variance_threshold (float): Variance threshold for triggering (0-1).
            max_parameter_change (Optional[float]): Max relative parameter change (0.0 to 1.0).
                Defaults to 0.2.
            time_window (Optional[float]): Number of days of recent data to use for optimization.
                Defaults to 7.
            method (Optional[str]): Optimization method name. Defaults to 'nelder_mead'.
            max_iterations (Optional[int]): Maximum optimization iterations. Defaults to 50.
            objectives (Optional[List[str]]): List of outputs to match. Defaults to ['Q_ch4', 'pH'].
            weights (Optional[Dict[str, float]]): Objective weights for multi-objective cost.
            use_constraints (Optional[bool]): Whether to apply parameter box constraints.
                Defaults to True.
            trigger_reason (Optional[str]): Why this calibration runs, stored in the
                history. ``None`` derives it from the variance threshold.
            error_metric (Optional[str]): Error measure the objective minimises ('mse', 'rmse',
                'mae', 'mape', 'nse' or 'r2'). Defaults to 'rmse'.
            normalize (Optional[bool]): Divide every error by the mean measured value. Defaults to True.
            **kwargs (Any): Extra settings passed to the optimizer, on top of the
                ``optimizer_options`` of the settings.

        Returns:
            CalibrationResult: Results of the online calibration step.

        Raises:
            ValueError: If no parameters are specified and no history is available.
        """
        start_time = time.time()
        run = resolve_settings(
            self.settings or OnlineCalibrationSettings(),
            parameters=parameters,
            max_parameter_change=max_parameter_change,
            time_window=time_window,
            method=method,
            max_iterations=max_iterations,
            objectives=objectives,
            weights=weights,
            use_constraints=use_constraints,
            error_metric=error_metric,
            normalize=normalize,
            optimizer_options=merged_optimizer_options(self.settings, method, kwargs),
        )
        parameters = list(run.parameters) or None
        objectives, weights, method = list(run.objectives), run.weights, run.method
        max_parameter_change, time_window, max_iterations = run.max_parameter_change, run.time_window, run.max_iterations
        use_constraints, error_metric, normalize = run.use_constraints, run.error_metric, run.normalize

        if parameters is None:
            if self.state.parameter_history:
                parameters = list(self.state.parameter_history[-1].parameters.keys())
            else:
                raise ValueError("No parameters specified and no calibration history available")

        if current_parameters is None:
            current_parameters = self._get_current_parameters()

        windowed_data = self._extract_time_window(measurements, time_window)
        current_variance = self._calculate_prediction_variance(windowed_data, current_parameters, objectives)
        self.state.current_variance = current_variance

        param_bounds = self._setup_online_bounds(parameters, current_parameters, max_parameter_change)

        def simulator_wrapper(params: dict[str, float]) -> dict[str, np.ndarray]:
            return self.simulator.simulate_with_parameters(params, windowed_data)

        measurements_dict: dict[str, np.ndarray] = {
            obj: windowed_data.get_measurement(obj).values for obj in objectives if obj in windowed_data.data.columns
        }

        objective_func: Callable[[np.ndarray], float] = MultiObjectiveFunction(
            simulator=simulator_wrapper,
            measurements_dict=measurements_dict,
            objectives=objectives,
            weights=weights or {obj: 1.0 / len(objectives) for obj in objectives},
            parameter_names=parameters,
            error_metric=error_metric,
            normalize=normalize,
        )

        obj_func_final: Callable[[np.ndarray], float]
        if use_constraints:
            constraints = ParameterConstraints()
            for p, (lb, ub) in param_bounds.items():
                constraints.add_box_constraint(p, lb, ub, hard=True)

            def penalized_objective(x: np.ndarray) -> float:
                params = {name: val for name, val in zip(parameters, x)}
                return objective_func(x) + constraints.calculate_penalty(params)

            obj_func_final = penalized_objective
        else:
            obj_func_final = objective_func

        optimizer = create_optimizer(
            method=method, bounds=param_bounds, max_iterations=max_iterations, verbose=self.verbose, **run.optimizer_options
        )

        initial_guess = np.array(
            [current_parameters.get(p, self.parameter_bounds.get_default_values([p])[p]) for p in parameters]
        )
        opt_result = optimizer.optimize(obj_func_final, initial_guess=initial_guess)

        validation_metrics: dict[str, float] = {}
        if opt_result.success:
            val_res = self.validator.validate(
                parameters=opt_result.parameter_dict, measurements=windowed_data, objectives=objectives
            )
            validation_metrics = {f"{obj}_{k}": float(getattr(m, k)) for obj, m in val_res.items() for k in ["rmse", "r2"]}

        self.state.total_calibrations += 1
        now = self._now(windowed_data)
        self.state.last_calibration_time = now
        drift = trigger_reason == "drift"
        reference_deviation = self.state.reference_deviation if drift else None
        current_deviation = self.state.current_deviation if drift else None
        if self.trigger.mode == "relative":
            self.state.reset_reference(now)

        if trigger_reason is None:
            trigger_reason = "variance_threshold" if current_variance > variance_threshold else "manual"
        history_entry = ParameterChangeHistory(
            timestamp=now,
            parameters=opt_result.parameter_dict.copy(),
            trigger_reason=trigger_reason,
            objective_value=float(opt_result.fun),
            variance=float(current_variance),
            success=bool(opt_result.success),
            reference_deviation=reference_deviation,
            current_deviation=current_deviation,
        )
        self.state.parameter_history.append(history_entry)

        return CalibrationResult(
            success=opt_result.success,
            parameters=opt_result.parameter_dict,
            initial_parameters=current_parameters,
            objective_value=float(opt_result.fun),
            n_iterations=int(opt_result.nit),
            execution_time=time.time() - start_time,
            method=method,
            message=str(getattr(opt_result, "message", "Online calibration completed")),
            validation_metrics=validation_metrics,
            settings={
                "online": run_document(run.model_copy(update={"parameters": parameters})),
                "trigger": TriggerSettings.from_trigger(self.trigger).to_document(),
            },
        )

    def should_recalibrate(
        self,
        recent_measurements: MeasurementData,
        objectives: list[str] | None = None,
        current_parameters: dict[str, float] | None = None,
    ) -> tuple[bool, str]:
        """
        Check if re-calibration should be triggered based on prediction error.

        Args:
            recent_measurements (MeasurementData): Recent plant data.
            objectives (Optional[List[str]]): Variables to monitor for error.
            current_parameters (Optional[Dict[str, float]]): Parameters the plant
                runs with. ``None`` reads them from the plant.

        Returns:
            Tuple[bool, str]: (should_recalibrate, reason_string).
        """
        if not self.trigger.enabled:
            return False, "Disabled"

        if objectives is None:
            objectives = list((self.settings or OnlineCalibrationSettings()).objectives)
        if current_parameters is None:
            current_parameters = self._get_current_parameters()

        if self.trigger.mode == "relative":
            return self._should_recalibrate_relative(recent_measurements, objectives, current_parameters)

        if self.state.last_calibration_time:
            hours = (datetime.now(timezone.utc) - self.state.last_calibration_time).total_seconds() / 3600
            if hours < self.trigger.time_threshold:
                return False, f"Too soon since last calibration ({hours:.1f}h)"

        variance = self._calculate_prediction_variance(recent_measurements, current_parameters, objectives)
        self.state.current_variance = variance

        if variance > self.trigger.variance_threshold:
            self.state.consecutive_violations += 1
            if self.state.consecutive_violations >= self.trigger.consecutive_violations:
                return True, f"Variance {variance:.4f} > {self.trigger.variance_threshold}"
        else:
            self.state.consecutive_violations = 0

        return False, "Prediction within accuracy threshold"

    def _should_recalibrate_relative(
        self, measurements: MeasurementData, objectives: list[str], parameters: dict[str, float]
    ) -> tuple[bool, str]:
        """
        Relative drift check: compare today's deviation with the one after the last calibration.

        Every check computes the deviation over the last ``monitor_days``. Checks
        within the reference period, whose window lies inside it, are collected;
        when the period is over their mean and scatter become the reference. Time
        is read from the data, so the check works on recorded data as well as
        live. Without a calibration so far, the reference period starts at the
        first timestamp of ``measurements``.

        Args:
            measurements (MeasurementData): Plant data up to now.
            objectives (List[str]): Variables to compare.
            parameters (Dict[str, float]): Parameters the plant runs with.

        Returns:
            Tuple[bool, str]: (should_recalibrate, reason_string).
        """
        trig, st = self.trigger, self.state
        now = self._now(measurements)
        if st.reference_start is None:
            st.reference_start = _to_datetime(measurements.data.index[0])

        deviation = self._deviation(self._extract_time_window(measurements, trig.monitor_days), parameters, objectives)
        st.current_deviation = deviation
        st.deviation_history.append((now, deviation))
        if np.isnan(deviation):
            return False, "Deviation could not be computed"

        if st.reference_deviation is None:
            end = st.reference_start + timedelta(days=trig.reference_days)
            if now < end:
                if now >= st.reference_start + timedelta(days=trig.monitor_days):
                    st.reference_samples.append(deviation)
                elapsed = (now - st.reference_start).total_seconds() / 86400.0
                return False, (
                    f"Collecting reference ({elapsed:.1f} of {trig.reference_days:g} d, "
                    f"{len(st.reference_samples)} samples)"
                )
            samples = st.reference_samples or [deviation]
            st.reference_deviation = float(np.mean(samples))
            st.reference_spread = float(np.std(samples))
            st.reference_complete_at = now

        if st.last_calibration_time is not None:
            hours = (now - st.last_calibration_time).total_seconds() / 3600.0
            if hours < trig.time_threshold:
                return False, f"Too soon since last calibration ({hours:.1f}h)"

        reference, spread = st.reference_deviation, st.reference_spread or 0.0
        limit = max(trig.factor * reference, reference + trig.z * spread)
        if deviation > limit:
            st.consecutive_violations += 1
            if st.consecutive_violations >= trig.consecutive_violations:
                return True, (
                    f"Deviation {deviation:.4f} > {limit:.4f} (reference {reference:.4f}) "
                    f"for {st.consecutive_violations} checks"
                )
            return False, (
                f"Deviation {deviation:.4f} > {limit:.4f}, violation "
                f"{st.consecutive_violations} of {trig.consecutive_violations}"
            )
        st.consecutive_violations = 0
        return False, f"Deviation {deviation:.4f} within {limit:.4f} (reference {reference:.4f})"

    def check_and_calibrate(
        self,
        measurements: MeasurementData,
        parameters: list[str] | None = None,
        objectives: list[str] | None = None,
        require_improvement: bool | None = None,
        **calibrate_kwargs: Any,
    ) -> CalibrationResult | None:
        """
        Run the trigger and, if it fires, re-calibrate and apply the result.

        One call per new batch of data. The result is applied to the plant only
        if the optimiser converged and, with ``require_improvement``, the
        deviation on the fitted window got smaller. A rejected result leaves the
        parameters and the trigger's reference as they were. The plant's state
        has to match the start of the windows, so pass ``time_window`` equal to
        ``trigger.monitor_days`` or run the two steps yourself (see notebook 06).

        ``objectives``, ``require_improvement`` and ``time_window`` fall back to
        :attr:`settings` like the arguments of :meth:`calibrate`.

        Args:
            measurements (MeasurementData): Plant data up to now.
            parameters (Optional[List[str]]): Parameters to adjust; see :meth:`calibrate`.
            objectives (Optional[List[str]]): Variables to compare and to fit. Defaults to
                ['Q_ch4', 'pH'].
            require_improvement (Optional[bool]): Reject a result that does not reduce the
                deviation. Defaults to True.
            **calibrate_kwargs (Any): Passed on to :meth:`calibrate` (``current_parameters``,
                ``time_window``, ``max_parameter_change``, ``method``, ...).

        Returns:
            Optional[CalibrationResult]: ``None`` when nothing was triggered,
            otherwise the result; ``result.success`` tells whether it was applied,
            ``result.validation_metrics`` holds ``deviation_before`` and
            ``deviation_after``.
        """
        settings = self.settings or OnlineCalibrationSettings()
        if objectives is None:
            objectives = list(settings.objectives)
        if require_improvement is None:
            require_improvement = settings.require_improvement
        current = calibrate_kwargs.pop("current_parameters", None) or self._get_current_parameters()
        should, reason = self.should_recalibrate(measurements, objectives, current)
        if not should:
            return None
        if self.verbose:
            print(f"Re-calibration triggered: {reason}")

        window = self._extract_time_window(measurements, calibrate_kwargs.get("time_window") or settings.time_window)
        before = self._deviation(window, current, objectives)
        saved = self.state.reference_snapshot()

        result = self.calibrate(
            measurements,
            parameters=parameters,
            current_parameters=current,
            objectives=objectives,
            trigger_reason="drift" if self.trigger.mode == "relative" else "variance_threshold",
            **calibrate_kwargs,
        )
        after = self._deviation(window, result.parameters, objectives) if result.success else float("nan")
        result.validation_metrics["deviation_before"] = float(before)
        result.validation_metrics["deviation_after"] = float(after)

        accepted = result.success and (not require_improvement or after < before)
        if accepted:
            self.apply_calibration(result)
            return result

        if result.success:
            result.success = False
            result.message = f"Rejected: deviation {before:.4f} -> {after:.4f} is no improvement; {result.message}"
        self.state.parameter_history[-1].success = False
        if self.trigger.mode == "relative":
            # The plant keeps its parameters, so the old reference still describes it.
            self.state.restore_reference(saved)
        return result

    def apply_calibration(self, result: CalibrationResult) -> None:
        """
        Apply calibrated parameters to the underlying plant model.

        Args:
            result (CalibrationResult): The result containing new parameter values.
        """
        for component in self.plant.components.values():
            if component.component_type.value == "digester":
                component.apply_calibration_parameters(result.parameters)

    def _extract_time_window(self, measurements: MeasurementData, window_days: float) -> MeasurementData:
        """
        Extract a recent time window from the measurement dataset.

        Args:
            measurements (MeasurementData): Full dataset.
            window_days (float): Number of days to extract from the end.

        Returns:
            MeasurementData: The rows after ``last - window_days`` up to the last row,
            so an hourly record gives exactly ``24 * window_days`` rows.
        """
        start = measurements.data.index[-1] - timedelta(days=window_days)
        return MeasurementData(
            measurements.data[measurements.data.index > start].copy(), metadata=measurements.metadata.copy()
        )

    def _now(self, measurements: MeasurementData) -> datetime:
        """
        The current time of a check: the data's last timestamp in relative mode, else the clock.

        Args:
            measurements (MeasurementData): Data of the check or calibration.

        Returns:
            datetime: Time to stamp the state with.
        """
        if self.trigger.mode == "relative":
            return _to_datetime(measurements.data.index[-1])
        return datetime.now(timezone.utc)

    def _residual_pairs(
        self, measurements: MeasurementData, parameters: dict[str, float], objectives: list[str]
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """
        Simulate once and pair measured with modelled values per objective.

        Args:
            measurements (MeasurementData): Window to simulate.
            parameters (Dict[str, float]): Parameters to simulate with.
            objectives (List[str]): Variables to compare.

        Returns:
            Dict[str, Tuple[np.ndarray, np.ndarray]]: ``objective -> (measured, modelled)``,
            cut to a common length; empty if the simulation failed.
        """
        try:
            outputs = self.simulator.simulate_with_parameters(parameters, measurements)
        except Exception as exc:  # noqa: BLE001 - a failed simulation must not break the trigger check
            if self.verbose:
                print(f"Deviation estimate failed: {exc}")
            return {}
        pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for obj in objectives:
            if obj not in outputs or obj not in measurements.data.columns:
                continue
            m = np.asarray(measurements.get_measurement(obj).values, dtype=float)
            s = np.atleast_1d(np.asarray(outputs[obj], dtype=float))
            n = min(len(m), len(s))
            pairs[obj] = (m[:n], s[:n])
        return pairs

    @staticmethod
    def _nrmse(measured: np.ndarray, modelled: np.ndarray) -> float:
        """
        Root mean square of the residual relative to the mean measured magnitude.

        Unlike a standard deviation this keeps a constant offset, which is how a
        drifted parameter shows up.

        Args:
            measured (np.ndarray): Measured values.
            modelled (np.ndarray): Modelled values of the same length.

        Returns:
            float: Normalised RMSE; ``nan`` without a valid pair.
        """
        valid = ~(np.isnan(measured) | np.isnan(modelled))
        if not np.any(valid):
            return float("nan")
        residual = measured[valid] - modelled[valid]
        return float(np.sqrt(np.mean(residual**2)) / (np.mean(np.abs(measured[valid])) + 1e-10))

    def _deviation(self, measurements: MeasurementData, parameters: dict[str, float], objectives: list[str]) -> float:
        """
        Deviation between model and measurement over one window, mean over the objectives.

        Args:
            measurements (MeasurementData): Window to compare.
            parameters (Dict[str, float]): Parameters to simulate with.
            objectives (List[str]): Variables to compare.

        Returns:
            float: Mean normalised RMSE; ``nan`` if nothing could be compared.
        """
        values = [self._nrmse(m, s) for m, s in self._residual_pairs(measurements, parameters, objectives).values()]
        values = [v for v in values if not np.isnan(v)]
        return float(np.mean(values)) if values else float("nan")

    def _calculate_prediction_variance(
        self, measurements: MeasurementData, parameters: dict[str, float], objectives: list[str]
    ) -> float:
        """
        Calculate relative prediction variance for current parameters.

        Args:
            measurements (MeasurementData): Reference measurements.
            parameters (Dict[str, float]): Parameters to test.
            objectives (List[str]): Variables to compare.

        Returns:
            float: Normalized mean variance across all objectives.
        """
        try:
            outputs = self.simulator.simulate_with_parameters(parameters, measurements)
            variances: list[float] = []
            for obj in objectives:
                if obj not in outputs:
                    continue
                m = measurements.get_measurement(obj).values
                s = np.atleast_1d(outputs[obj])
                length = min(len(m), len(s))
                m, s = m[:length], s[:length]
                valid = ~(np.isnan(m) | np.isnan(s))
                if not np.any(valid):
                    continue
                res = m[valid] - s[valid]
                variances.append(float(np.std(res) / (np.mean(np.abs(m[valid])) + 1e-10)))
            return float(np.mean(variances)) if variances else 0.0
        except Exception as exc:  # noqa: BLE001 - a failed simulation must not break the trigger check
            if self.verbose:
                print(f"Variance estimate failed, assuming 0.0: {exc}")
            return 0.0

    def _setup_online_bounds(
        self, parameters: list[str], current_params: dict[str, float], max_change: float
    ) -> dict[str, tuple[float, float]]:
        """
        Setup bounded parameter ranges relative to current values.

        Args:
            parameters (List[str]): Parameters to bound.
            current_params (Dict[str, float]): Current parameter values.
            max_change (float): Maximum allowed relative change.

        Returns:
            Dict[str, Tuple[float, float]]: Box constraints for the optimizer.
        """
        bounds: dict[str, tuple[float, float]] = {}
        for p in parameters:
            curr = current_params.get(p, 0.0)
            default = self.parameter_bounds.get_bounds_tuple(p) or (curr * 0.5, curr * 1.5)
            bounds[p] = (max(default[0], curr * (1 - max_change)), min(default[1], curr * (1 + max_change)))
        return bounds
