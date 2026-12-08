"""A calibrator that follows the newest settings of a service."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pyadm1.settings import SettingsBound, SettingsService

from .models import CalibrationSettings, apply_settings


class BoundCalibrator(SettingsBound[CalibrationSettings]):
    """A calibrator that applies the newest settings version before every run.

    ``calibrate``, ``check_and_calibrate``, ``run_initial_calibration`` and
    ``run_online_calibration`` call :meth:`sync` first and record the version
    they ran with in :attr:`versions_used`; every other attribute is passed to
    the wrapped calibrator.

    Args:
        calibrator: A :class:`Calibrator`, :class:`InitialCalibrator` or
            :class:`OnlineCalibrator`.
        service: Source of the settings.
        runtime: Unused by the calibration; present for the common signature.

    Example:
        >>> service = SettingsService(InMemorySettingsStore(CalibrationSettings), initial=read_settings(calibrator))
        >>> bound = BoundCalibrator(calibrator, service)
        >>> service.apply({"online": {"max_iterations": 20}}, author="tyn", reason="Faster nightly run")
        >>> result = bound.calibrate(data)          # runs with version 2
    """

    def __init__(
        self, calibrator: Any, service: SettingsService[CalibrationSettings], runtime: Mapping[str, Any] | None = None
    ) -> None:
        super().__init__(calibrator, service, apply_settings, runtime)

    def _run(self, name: str, *args: Any, **kwargs: Any) -> Any:
        self.versions_used.append(self.sync())
        return getattr(self.target, name)(*args, **kwargs)

    def calibrate(self, *args: Any, **kwargs: Any) -> Any:
        """Sync, then :meth:`calibrate` of the wrapped calibrator."""
        return self._run("calibrate", *args, **kwargs)

    def check_and_calibrate(self, *args: Any, **kwargs: Any) -> Any:
        """Sync, then :meth:`check_and_calibrate` of the wrapped calibrator."""
        return self._run("check_and_calibrate", *args, **kwargs)

    def run_initial_calibration(self, *args: Any, **kwargs: Any) -> Any:
        """Sync, then :meth:`Calibrator.run_initial_calibration`."""
        return self._run("run_initial_calibration", *args, **kwargs)

    def run_online_calibration(self, *args: Any, **kwargs: Any) -> Any:
        """Sync, then :meth:`Calibrator.run_online_calibration`."""
        return self._run("run_online_calibration", *args, **kwargs)


__all__ = ["BoundCalibrator"]
