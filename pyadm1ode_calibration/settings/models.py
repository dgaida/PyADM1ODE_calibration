"""Settings of the calibration that may be changed through an API.

:class:`CalibrationSettings` holds what an operator or a service above this
package may tune on a running calibrator without touching code: how the
initial calibration fits (:class:`InitialCalibrationSettings`), how the online
recalibration fits (:class:`OnlineCalibrationSettings`), when it is triggered
(:class:`TriggerSettings`) and the physical range of every parameter
(:class:`BoundSettings`). The plant, the measurement data and the state of the
online trigger are not settings: the plant is configuration of pyadm1, the data
is input, the state is what the calibrator learned.

:func:`read_settings` takes the current values from a calibrator and
:func:`apply_settings` puts settings into it. Afterwards ``calibrate()`` uses
the settings as defaults for every argument that is not given explicitly, so a
plain ``calibrator.calibrate(data)`` follows the settings.

Example:
    >>> settings = read_settings(calibrator)
    >>> changed = settings.model_copy(update={"online": {...}})
    >>> apply_settings(calibrator, changed)
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from pyadm1.settings import STRICT, SettingsModel, SettingsValidationError, validation_messages
from pydantic import Field, ValidationError, field_validator, model_validator

from ..calibration.core.simulator import AVAILABLE_CHANNELS, available_channels, is_channel
from ..calibration.optimization.optimizer import (
    available_optimizers,
    canonical_method,
    describe_optimizer,
    optimizer_options_model,
)
from ..calibration.parameter_bounds import BoundType, ParameterBound, ParameterBounds, create_default_bounds

if TYPE_CHECKING:  # pragma: no cover
    from ..calibration.methods.online import OnlineCalibrationTrigger

#: Error metrics the objective functions know, see :class:`MultiObjectiveFunction`.
ErrorMetric = Literal["mse", "rmse", "mae", "mape", "nse", "r2"]

TSettings = TypeVar("TSettings", bound=SettingsModel)


# ----------------------------------------------------------------------
# Parts
# ----------------------------------------------------------------------
class FitSettings(SettingsModel):
    """What the initial and the online calibration have in common: the fit.

    Attributes:
        parameters: Names of the ADM1 parameters to calibrate; empty means not
            set, then ``calibrate`` needs them as an argument.
        objectives: Output channels to match, see :func:`available_channels`.
        weights: Weight per objective ``{channel: weight}``; ``None`` weights
            every objective alike. The keys must be objectives.
        method: Optimizer name or alias, see :func:`available_optimizers`.
        optimizer_options: Options of that optimizer, checked against
            :func:`describe_optimizer`.
        max_iterations: Iteration budget of the optimizer.
        use_constraints: Add a penalty for leaving the search box.
        error_metric: Error measure the objective minimises.
        normalize: Divide every error by the mean measured value, so channels
            of different magnitude count alike.
    """

    model_config = STRICT

    parameters: list[str] = Field(
        default_factory=list, description="ADM1 parameters to calibrate; empty means the call must name them."
    )
    objectives: list[str] = Field(["Q_ch4"], min_length=1, description="Output channels to match, see available_channels().")
    weights: dict[str, float] | None = Field(
        None, description="Weight per objective {channel: weight}; null weights every objective alike."
    )
    method: str = Field("differential_evolution", description="Optimizer name or alias, see available_optimizers().")
    optimizer_options: dict[str, Any] = Field(
        default_factory=dict, description="Options of the optimizer, see describe_optimizer(method)."
    )
    max_iterations: int = Field(100, ge=1, description="Iteration budget of the optimizer.")
    use_constraints: bool = Field(False, description="Add a penalty for leaving the search box.")
    error_metric: ErrorMetric = Field("rmse", description="Error measure the objective minimises.")
    normalize: bool = Field(True, description="Divide every error by the mean measured value.")

    @field_validator("parameters")
    @classmethod
    def _distinct_parameters(cls, value: list[str]) -> list[str]:
        if any(not name for name in value):
            raise ValueError("parameter names must not be empty")
        duplicates = sorted({name for name in value if value.count(name) > 1})
        if duplicates:
            raise ValueError(f"parameter(s) {duplicates} listed twice")
        return value

    @field_validator("objectives")
    @classmethod
    def _known_channels(cls, value: list[str]) -> list[str]:
        unknown = sorted(name for name in value if not is_channel(name))
        if unknown:
            raise ValueError(f"unknown channel(s) {unknown}; known are {list(AVAILABLE_CHANNELS)} and stored_<digester_id>")
        return value

    @field_validator("weights")
    @classmethod
    def _positive_weights(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        if value is not None:
            bad = sorted(name for name, weight in value.items() if weight < 0)
            if bad:
                raise ValueError(f"weight(s) {bad} must not be negative")
            if value and not sum(value.values()) > 0:
                raise ValueError("at least one weight must be positive")
        return value

    @field_validator("method")
    @classmethod
    def _known_method(cls, value: str) -> str:
        canonical_method(value)  # raises ValueError with the available names
        return value

    @model_validator(mode="after")
    def _consistent(self) -> FitSettings:
        if self.weights:
            extra = sorted(set(self.weights) - set(self.objectives))
            if extra:
                raise ValueError(f"weights for {extra} that are not objectives {self.objectives}")
        try:
            optimizer_options_model(self.method).model_validate(self.optimizer_options)
        except ValidationError as exc:
            problems = "; ".join(validation_messages(exc))
            raise ValueError(f"optimizer_options for '{self.method}': {problems}") from None
        return self


class InitialCalibrationSettings(FitSettings):
    """How the initial calibration fits a model to a historical window.

    The defaults are those of :meth:`InitialCalibrator.calibrate`.

    Attributes:
        bounds: Search box per parameter ``{name: [lower, upper]}`` that
            replaces the physical bound of :attr:`CalibrationSettings.bounds`
            for this fit; ``None`` searches the physical bounds.
        validation_split: Share of the data held out for validation.
        population_size: Population per parameter of differential evolution.
        tolerance: Convergence tolerance of the optimizer.
        sensitivity_analysis: Run a local sensitivity analysis afterwards.
        check_identifiability: Screen the parameter set for collinearity first.
    """

    model_config = STRICT

    bounds: dict[str, tuple[float, float]] | None = Field(
        None, description="Search box per parameter {name: [lower, upper]} for this fit; null uses the physical bounds."
    )
    validation_split: float = Field(0.2, ge=0.0, le=0.9, description="Share of the data held out for validation [-].")
    population_size: int = Field(15, ge=1, description="Population per parameter of differential evolution.")
    tolerance: float = Field(1e-4, gt=0, description="Convergence tolerance of the optimizer.")
    sensitivity_analysis: bool = Field(True, description="Run a local sensitivity analysis after the fit.")
    check_identifiability: bool = Field(False, description="Screen the parameter set for collinearity before the fit.")

    @field_validator("bounds")
    @classmethod
    def _ordered_bounds(cls, value: dict[str, tuple[float, float]] | None) -> dict[str, tuple[float, float]] | None:
        if value is not None:
            bad = sorted(name for name, (lower, upper) in value.items() if not lower < upper)
            if bad:
                raise ValueError(f"search bound(s) {bad} need lower < upper")
        return value

    @model_validator(mode="after")
    def _bounds_for_parameters(self) -> InitialCalibrationSettings:
        if self.bounds:
            extra = sorted(set(self.bounds) - set(self.parameters))
            if extra:
                raise ValueError(f"search bounds for {extra} that are not in parameters {self.parameters}")
        return self


class OnlineCalibrationSettings(FitSettings):
    """How the online recalibration adjusts a running model.

    The defaults are those of :meth:`OnlineCalibrator.calibrate` and
    :meth:`OnlineCalibrator.check_and_calibrate`.

    Attributes:
        time_window: Days of recent data the fit uses.
        max_parameter_change: Largest relative change of a parameter per run.
        require_improvement: Apply a result only if the deviation got smaller.
    """

    model_config = STRICT

    objectives: list[str] = Field(
        ["Q_ch4", "pH"], min_length=1, description="Output channels to match, see available_channels()."
    )
    method: str = Field("nelder_mead", description="Optimizer name or alias, see available_optimizers().")
    max_iterations: int = Field(50, ge=1, description="Iteration budget of the optimizer.")
    use_constraints: bool = Field(True, description="Add a penalty for leaving the search box.")
    time_window: float = Field(7.0, gt=0, description="Days of recent data the fit uses [d].")
    max_parameter_change: float = Field(0.20, gt=0, le=1.0, description="Largest relative change of a parameter per run [-].")
    require_improvement: bool = Field(True, description="Apply a result only if the deviation got smaller.")


class TriggerSettings(SettingsModel):
    """When the online recalibration runs, see :class:`OnlineCalibrationTrigger`.

    Attributes:
        enabled: Whether the trigger may fire at all.
        mode: ``"fixed"`` compares the prediction variance with
            ``variance_threshold``; ``"relative"`` compares the deviation of
            the last ``monitor_days`` with the one measured after the last
            calibration.
        variance_threshold: Variance that fires the fixed mode [-].
        time_threshold: Least time between two calibrations [h].
        consecutive_violations: Checks in a row that must violate the limit.
        reference_days: Days after a calibration that form the reference (relative mode).
        monitor_days: Length of the window whose deviation is checked (relative mode).
        factor: The deviation may grow to this multiple of the reference (relative mode).
        z: Or to ``z`` reference spreads above the reference, whichever is larger.
    """

    model_config = STRICT

    enabled: bool = Field(True, description="Whether the trigger may fire at all.")
    mode: Literal["fixed", "relative"] = Field("fixed", description="Fixed variance threshold or relative drift.")
    variance_threshold: float = Field(0.15, gt=0, description="Prediction variance that fires the fixed mode [-].")
    time_threshold: float = Field(24.0, ge=0, description="Least time between two calibrations [h].")
    consecutive_violations: int = Field(3, ge=1, description="Checks in a row that must violate the limit.")
    reference_days: float = Field(7.0, gt=0, description="Days after a calibration that form the reference [d].")
    monitor_days: float = Field(2.0, gt=0, description="Length of the window whose deviation is checked [d].")
    factor: float = Field(1.5, ge=1.0, description="Allowed multiple of the reference deviation [-].")
    z: float = Field(3.0, ge=0, description="Allowed reference spreads above the reference deviation [-].")

    @classmethod
    def from_trigger(cls, trigger: OnlineCalibrationTrigger) -> TriggerSettings:
        """The settings of a trigger object.

        Args:
            trigger: The trigger of a running :class:`OnlineCalibrator`.

        Returns:
            Its fields as settings.
        """
        return cls(**dataclasses.asdict(trigger))

    def to_trigger(self) -> OnlineCalibrationTrigger:
        """A new trigger object with these settings."""
        from ..calibration.methods.online import OnlineCalibrationTrigger

        return OnlineCalibrationTrigger(**self.model_dump())

    def apply_to(self, trigger: OnlineCalibrationTrigger) -> None:
        """Put these settings into an existing trigger, keeping the object.

        Args:
            trigger: The trigger to change; a calibrator and its state keep
                referring to it.
        """
        for name, value in self.model_dump().items():
            setattr(trigger, name, value)


class BoundSettings(SettingsModel):
    """Physical range of one parameter, see :class:`ParameterBound`.

    Attributes:
        lower: Lower bound.
        upper: Upper bound.
        default: Start value of a calibration, within the bounds.
        bound_type: ``"hard"`` must not be left, ``"soft"`` may be left at a
            penalty, ``"fixed"`` is not calibrated.
        penalty_weight: Weight of the penalty of a soft bound.
        substrate_dependent: Whether the range depends on the substrate.
        description: What the parameter is.
        unit: Its unit.
    """

    model_config = STRICT

    lower: float = Field(description="Lower bound.")
    upper: float = Field(description="Upper bound.")
    default: float = Field(description="Start value of a calibration, within the bounds.")
    bound_type: Literal["hard", "soft", "fixed"] = Field("hard", description="hard, soft (penalty) or fixed.")
    penalty_weight: float = Field(1.0, ge=0, description="Weight of the penalty of a soft bound.")
    substrate_dependent: bool = Field(False, description="Whether the range depends on the substrate.")
    description: str = Field("", description="What the parameter is.")
    unit: str = Field("", description="Unit of the parameter.")

    @model_validator(mode="after")
    def _ordered(self) -> BoundSettings:
        if not self.lower <= self.default <= self.upper:
            raise ValueError(f"need lower <= default <= upper, got {self.lower} <= {self.default} <= {self.upper}")
        return self

    @classmethod
    def from_bound(cls, bound: ParameterBound) -> BoundSettings:
        """The settings of one :class:`ParameterBound`."""
        return cls(
            lower=float(bound.lower),
            upper=float(bound.upper),
            default=float(bound.default),
            bound_type=bound.bound_type.value,
            penalty_weight=float(bound.penalty_weight),
            substrate_dependent=bool(bound.substrate_dependent),
            description=bound.description,
            unit=bound.unit,
        )

    def to_bound(self, name: str) -> ParameterBound:
        """A :class:`ParameterBound` with these settings.

        Args:
            name: The parameter name, which the settings are keyed by.
        """
        return ParameterBound(name=name, **{**self.model_dump(), "bound_type": BoundType(self.bound_type)})


def bounds_from_manager(manager: ParameterBounds) -> dict[str, BoundSettings]:
    """The settings of every bound of a :class:`ParameterBounds` manager."""
    return {name: BoundSettings.from_bound(bound) for name, bound in manager.bounds.items()}


def bounds_to_manager(bounds: Mapping[str, BoundSettings], manager: ParameterBounds | None = None) -> ParameterBounds:
    """Put bound settings into a :class:`ParameterBounds` manager.

    Args:
        bounds: Settings keyed by parameter name.
        manager: The manager to fill; its bounds are replaced as a whole, so a
            parameter that is no longer listed disappears. ``None`` makes a new one.

    Returns:
        The manager.
    """
    manager = manager if manager is not None else ParameterBounds()
    manager.bounds.clear()
    for name, item in bounds.items():
        manager.bounds[name] = item.to_bound(name)
    return manager


def default_bounds() -> dict[str, BoundSettings]:
    """The settings of :func:`create_default_bounds`, the literature ranges."""
    return bounds_from_manager(create_default_bounds())


# ----------------------------------------------------------------------
# All settings
# ----------------------------------------------------------------------
class CalibrationSettings(SettingsModel):
    """Everything about a running calibrator that may be changed through an API.

    Attributes:
        initial: The initial calibration.
        online: The online recalibration.
        trigger: When the online recalibration runs.
        bounds: Physical range and start value per parameter, keyed by name.
            Every parameter of the initial calibration needs one, because its
            start value comes from here.
    """

    model_config = STRICT

    initial: InitialCalibrationSettings = Field(
        default_factory=InitialCalibrationSettings, description="The initial calibration."
    )
    online: OnlineCalibrationSettings = Field(
        default_factory=OnlineCalibrationSettings, description="The online recalibration."
    )
    trigger: TriggerSettings = Field(default_factory=TriggerSettings, description="When the online recalibration runs.")
    bounds: dict[str, BoundSettings] = Field(
        default_factory=default_bounds, description="Physical range and start value per parameter, keyed by name."
    )

    @classmethod
    def prepare_patch(cls, document: dict[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
        """Drop the optimizer options of a part whose optimizer the patch changes.

        Options belong to one optimizer, so a patch that switches ``method``
        without giving ``optimizer_options`` starts from empty options instead
        of failing on the options of the old optimizer.
        """
        for part in ("initial", "online"):
            change = patch.get(part)
            if not isinstance(change, Mapping) or "method" not in change or "optimizer_options" in change:
                continue
            current = dict(document.get(part) or {})
            try:
                same = canonical_method(str(change["method"])) == canonical_method(str(current.get("method", "")))
            except ValueError:
                same = False  # the validation names the unknown optimizer
            if not same:
                document[part] = {**current, "optimizer_options": {}}
        return document

    @model_validator(mode="after")
    def _initial_parameters_have_bounds(self) -> CalibrationSettings:
        missing = sorted(set(self.initial.parameters) - set(self.bounds))
        if missing:
            raise ValueError(f"initial.parameters {missing} have no entry in bounds, so no start value")
        return self


# ----------------------------------------------------------------------
# Resolving a call against the settings
# ----------------------------------------------------------------------
def resolve_settings(settings: TSettings, **given: Any) -> TSettings:
    """The settings of one run: stored values, replaced by the arguments given explicitly.

    Args:
        settings: The stored settings, or the defaults.
        **given: The arguments of the call; ``None`` means not given.

    Returns:
        A copy with the given values. It is not validated, so a direct call
        keeps working the way it did without settings.
    """
    return settings.model_copy(update={name: value for name, value in given.items() if value is not None})


def merged_optimizer_options(settings: FitSettings | None, method: str | None, given: Mapping[str, Any]) -> dict[str, Any]:
    """The optimizer options of one run: the stored ones, if they fit the optimizer, under the given ones.

    Args:
        settings: The stored settings; ``None`` for the defaults.
        method: The optimizer the call asked for; ``None`` for the stored one.
        given: Options given in the call.

    Returns:
        The stored ``optimizer_options`` updated with ``given`` when the run
        uses the stored optimizer; only ``given`` when the call switched to
        another optimizer, because options belong to one optimizer.
    """
    if settings is None or (method is not None and canonical_method(method) != canonical_method(settings.method)):
        return dict(given)
    return {**settings.optimizer_options, **given}


def run_document(settings: SettingsModel) -> dict[str, Any]:
    """The document of the settings a run used, for :attr:`CalibrationResult.settings`.

    Options that are not JSON (a gradient function, for example) are written
    as their ``repr``.
    """
    document = settings.model_dump()
    options = document.get("optimizer_options")
    if isinstance(options, dict):
        document["optimizer_options"] = {k: v if _is_json(v) else repr(v) for k, v in options.items()}
    return type(settings).model_construct(**document).model_dump(mode="json")


def _is_json(value: Any) -> bool:
    if isinstance(value, (list, tuple)):
        return all(_is_json(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _is_json(v) for k, v in value.items())
    return value is None or isinstance(value, (bool, int, float, str))


# ----------------------------------------------------------------------
# Reading from and applying to a calibrator
# ----------------------------------------------------------------------
def read_settings(calibrator: Any) -> CalibrationSettings:
    """The current settings of a calibrator.

    Args:
        calibrator: A :class:`Calibrator`, :class:`InitialCalibrator` or
            :class:`OnlineCalibrator`.

    Returns:
        Its settings: the stored fit settings (the defaults if none were
        applied), the trigger and the bounds as they are now. A part the
        calibrator does not have keeps its defaults.

    Raises:
        TypeError: For an object that is not a calibrator.
    """
    from ..calibration import Calibrator, InitialCalibrator, OnlineCalibrator

    if isinstance(calibrator, Calibrator):
        initial, online = calibrator.initial_calibrator, calibrator.online_calibrator
    elif isinstance(calibrator, InitialCalibrator):
        initial, online = calibrator, None
    elif isinstance(calibrator, OnlineCalibrator):
        initial, online = None, calibrator
    else:
        raise TypeError(f"Expected a Calibrator, InitialCalibrator or OnlineCalibrator, got {type(calibrator).__name__}.")

    parts: dict[str, Any] = {}
    if initial is not None:
        parts["initial"] = initial.settings or InitialCalibrationSettings()
        parts["bounds"] = bounds_from_manager(initial.parameter_bounds)
    if online is not None:
        parts["online"] = online.settings or OnlineCalibrationSettings()
        parts["trigger"] = TriggerSettings.from_trigger(online.trigger)
        parts["bounds"] = bounds_from_manager(online.parameter_bounds)
    return CalibrationSettings(**parts)


def apply_settings(calibrator: Any, settings: CalibrationSettings, runtime: Mapping[str, Any] | None = None) -> None:
    """Put settings into a calibrator.

    The fit settings are stored on the calibrator and become the defaults of
    its ``calibrate`` (and ``check_and_calibrate``) arguments; the trigger and
    the bounds manager are changed in place, so objects that refer to them,
    such as the online state, keep working. Bounds are replaced as a whole.

    Args:
        calibrator: A :class:`Calibrator`, :class:`InitialCalibrator` or
            :class:`OnlineCalibrator`.
        settings: The settings.
        runtime: Unused; present so every package's ``apply_settings`` has the
            same signature.

    Raises:
        TypeError: For an object that is not a calibrator.
    """
    from ..calibration import Calibrator, InitialCalibrator, OnlineCalibrator

    if isinstance(calibrator, Calibrator):
        calibrator.settings = settings
        apply_settings(calibrator.initial_calibrator, settings)
        apply_settings(calibrator.online_calibrator, settings)
    elif isinstance(calibrator, InitialCalibrator):
        calibrator.settings = settings.initial
        bounds_to_manager(settings.bounds, calibrator.parameter_bounds)
    elif isinstance(calibrator, OnlineCalibrator):
        calibrator.settings = settings.online
        settings.trigger.apply_to(calibrator.trigger)
        bounds_to_manager(settings.bounds, calibrator.parameter_bounds)
    else:
        raise TypeError(f"Expected a Calibrator, InitialCalibrator or OnlineCalibrator, got {type(calibrator).__name__}.")


__all__ = [
    "BoundSettings",
    "CalibrationSettings",
    "ErrorMetric",
    "FitSettings",
    "InitialCalibrationSettings",
    "OnlineCalibrationSettings",
    "SettingsValidationError",
    "TriggerSettings",
    "apply_settings",
    "available_channels",
    "available_optimizers",
    "bounds_from_manager",
    "bounds_to_manager",
    "default_bounds",
    "describe_optimizer",
    "merged_optimizer_options",
    "read_settings",
    "resolve_settings",
    "run_document",
]
