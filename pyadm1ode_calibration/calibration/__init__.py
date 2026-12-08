"""
Calibration framework for ADM1 models.

Provides tools for initial batch calibration and online re-calibration
of biogas plant model parameters.
"""

from typing import TYPE_CHECKING, Any

from .core.base_calibrator import BaseCalibrator
from .core.result import CalibrationResult
from .methods.initial import InitialCalibrator
from .methods.online import OnlineCalibrationTrigger, OnlineCalibrator
from .parameter_bounds import BoundType, ParameterBound, ParameterBounds, create_default_bounds
from .validation import CalibrationValidator, ValidationMetrics

if TYPE_CHECKING:
    from pyadm1ode_calibration.io.loaders.measurement_data import MeasurementData
    from pyadm1ode_calibration.settings.models import CalibrationSettings


class Calibrator:
    """
    Orchestration layer for calibration workflows.

    Provides a simplified interface for running both initial and online
    calibrations on a plant model. Both calibrators share the parameter bounds.

    Args:
        plant: The PyADM1ODE plant model instance.
        verbose (bool): Whether to enable verbose logging. Defaults to True.
        trigger (Optional[OnlineCalibrationTrigger]): Trigger of the online calibrator;
            defaults to the fixed mode.
        parameter_bounds (Optional[ParameterBounds]): Physical ranges and start values
            of the parameters; the literature defaults if None.
        time_varying_feed (bool): Apply the feed hour by hour instead of its mean.
        settings (Optional[CalibrationSettings]): Settings to apply at once, see
            :func:`~pyadm1ode_calibration.settings.apply_settings`. Their trigger and
            bounds replace the values of ``trigger`` and ``parameter_bounds``.

    Attributes:
        settings (Optional[CalibrationSettings]): The settings applied last; ``None``
            means the built-in defaults.
    """

    def __init__(
        self,
        plant: Any,
        verbose: bool = True,
        trigger: OnlineCalibrationTrigger | None = None,
        parameter_bounds: ParameterBounds | None = None,
        time_varying_feed: bool = False,
        settings: "CalibrationSettings | None" = None,
    ):
        self.plant = plant
        self.verbose = verbose
        bounds = parameter_bounds or create_default_bounds()
        self.initial_calibrator = InitialCalibrator(
            plant, verbose, time_varying_feed=time_varying_feed, parameter_bounds=bounds
        )
        self.online_calibrator = OnlineCalibrator(
            plant, verbose, parameter_bounds=bounds, time_varying_feed=time_varying_feed, trigger=trigger
        )
        self.settings: CalibrationSettings | None = None
        if settings is not None:
            from pyadm1ode_calibration.settings.models import apply_settings

            apply_settings(self, settings)

    @property
    def trigger(self) -> OnlineCalibrationTrigger:
        """The trigger of the online calibrator."""
        return self.online_calibrator.trigger

    def run_initial_calibration(
        self, measurements: "MeasurementData", parameters: list[str] | None = None, **kwargs: Any
    ) -> CalibrationResult:
        """
        Run initial batch calibration from historical data.

        Args:
            measurements: Historical measurement data.
            parameters: List of parameter names to calibrate; ``None`` takes them from the settings.
            **kwargs: Additional settings for InitialCalibrator.

        Returns:
            CalibrationResult: Results of the calibration.
        """
        return self.initial_calibrator.calibrate(measurements, parameters, **kwargs)

    def run_online_calibration(
        self, measurements: "MeasurementData", parameters: list[str] | None = None, **kwargs: Any
    ) -> CalibrationResult:
        """
        Run online re-calibration for real-time adjustments.

        Args:
            measurements: Recent measurement data.
            parameters: List of parameter names to calibrate; ``None`` takes them from
                the settings or the last calibration.
            **kwargs: Additional settings for OnlineCalibrator.

        Returns:
            CalibrationResult: Results of the calibration.
        """
        return self.online_calibrator.calibrate(measurements, parameters, **kwargs)

    def check_and_calibrate(
        self, measurements: "MeasurementData", parameters: list[str] | None = None, **kwargs: Any
    ) -> CalibrationResult | None:
        """
        Re-calibrate only when the online trigger fires, and apply the result.

        Args:
            measurements: Plant data up to now.
            parameters: Parameters to adjust; ``None`` repeats the last calibration's.
            **kwargs: Additional settings for :meth:`OnlineCalibrator.check_and_calibrate`.

        Returns:
            Optional[CalibrationResult]: ``None`` when nothing was triggered.
        """
        return self.online_calibrator.check_and_calibrate(measurements, parameters, **kwargs)

    def apply_calibration(self, result: CalibrationResult) -> None:
        """
        Apply calibration results to the plant model.

        Args:
            result (CalibrationResult): Result containing new parameters.
        """
        self.online_calibrator.apply_calibration(result)


__all__ = [
    "BaseCalibrator",
    "BoundType",
    "CalibrationResult",
    "CalibrationValidator",
    "Calibrator",
    "InitialCalibrator",
    "OnlineCalibrationTrigger",
    "OnlineCalibrator",
    "ParameterBound",
    "ParameterBounds",
    "ValidationMetrics",
    "create_default_bounds",
]
