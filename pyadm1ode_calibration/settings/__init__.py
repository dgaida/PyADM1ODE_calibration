"""Settings of the calibration that may be changed through an API.

The settings follow the framework of :mod:`pyadm1.settings`, which every
PyADM1ODE package shares:

- :class:`CalibrationSettings` is the root model; its parts are
  :class:`InitialCalibrationSettings`, :class:`OnlineCalibrationSettings`,
  :class:`TriggerSettings` and :class:`BoundSettings`,
- :func:`read_settings` and :func:`apply_settings` move values between the
  settings and a running calibrator,
- :class:`SettingsService` on a store keeps versions with author and reason,
  takes merge-patch changes and rolls back,
- :class:`BoundCalibrator` keeps a calibrator on the newest version.

:func:`available_optimizers`, :func:`describe_optimizer` and
:func:`available_channels` tell a client what the settings may contain.

Example:
    >>> from pyadm1ode_calibration.settings import (
    ...     BoundCalibrator, CalibrationSettings, InMemorySettingsStore, SettingsService, read_settings
    ... )
    >>> service = SettingsService(InMemorySettingsStore(CalibrationSettings), initial=read_settings(calibrator))
    >>> service.apply({"trigger": {"mode": "relative"}}, author="tyn", reason="Let the trigger learn")
    >>> bound = BoundCalibrator(calibrator, service)
    >>> bound.check_and_calibrate(data)
"""

from pyadm1.settings import (
    Guards,
    InMemorySettingsStore,
    JsonlSettingsStore,
    SettingsBound,
    SettingsChange,
    SettingsConflictError,
    SettingsService,
    SettingsValidationError,
    SettingsVersion,
)

from .bound import BoundCalibrator
from .models import (
    BoundSettings,
    CalibrationSettings,
    ErrorMetric,
    FitSettings,
    InitialCalibrationSettings,
    OnlineCalibrationSettings,
    TriggerSettings,
    apply_settings,
    available_channels,
    available_optimizers,
    bounds_from_manager,
    bounds_to_manager,
    default_bounds,
    describe_optimizer,
    read_settings,
)

__all__ = [
    "BoundCalibrator",
    "BoundSettings",
    "CalibrationSettings",
    "ErrorMetric",
    "FitSettings",
    "Guards",
    "InMemorySettingsStore",
    "InitialCalibrationSettings",
    "JsonlSettingsStore",
    "OnlineCalibrationSettings",
    "SettingsBound",
    "SettingsChange",
    "SettingsConflictError",
    "SettingsService",
    "SettingsValidationError",
    "SettingsVersion",
    "TriggerSettings",
    "apply_settings",
    "available_channels",
    "available_optimizers",
    "bounds_from_manager",
    "bounds_to_manager",
    "default_bounds",
    "describe_optimizer",
    "read_settings",
]
