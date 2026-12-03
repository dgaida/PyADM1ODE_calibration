# Settings through an API

Everything an operator or a service above this package may change on a running calibrator is one
Pydantic model, `CalibrationSettings`. It validates, converts to and from JSON and describes itself
with a JSON schema, so a REST or MCP layer can expose it directly. The same framework
(`pyadm1.settings`) is used by every PyADM1ODE package; only the model differs.

```python
from pyadm1ode_calibration.settings import CalibrationSettings

settings = CalibrationSettings()            # the built-in defaults
settings.to_document()                      # JSON-compatible dict
CalibrationSettings.describe()              # JSON schema, with a description per field
```

## The model

| Part | Class | Content |
|------|-------|---------|
| `initial` | `InitialCalibrationSettings` | arguments of `InitialCalibrator.calibrate`: `parameters`, `objectives`, `weights`, `method`, `optimizer_options`, `bounds` (search box per parameter), `validation_split`, `max_iterations`, `population_size`, `tolerance`, `sensitivity_analysis`, `use_constraints`, `check_identifiability`, `error_metric`, `normalize` |
| `online` | `OnlineCalibrationSettings` | arguments of `OnlineCalibrator.calibrate` and `check_and_calibrate`: `parameters`, `objectives`, `weights`, `method`, `optimizer_options`, `max_iterations`, `time_window`, `max_parameter_change`, `use_constraints`, `require_improvement`, `error_metric`, `normalize` |
| `trigger` | `TriggerSettings` | every field of `OnlineCalibrationTrigger`: `enabled`, `mode`, `variance_threshold`, `time_threshold`, `consecutive_violations`, `reference_days`, `monitor_days`, `factor`, `z` |
| `bounds` | `dict[str, BoundSettings]` | physical range and start value per parameter: `lower`, `upper`, `default`, `bound_type`, `penalty_weight`, `substrate_dependent`, `description`, `unit`; the literature values of `create_default_bounds()` by default |

The defaults are exactly the defaults of the calibrators, so an empty document means "as before".
Validation goes beyond types:

- `objectives` must be output channels of the simulator (`available_channels()`, plus  
  `stored_<digester_id>` for the gas storage), `weights` may only name objectives.  
- `method` must be a registered optimizer or alias (`available_optimizers()`), and  
  `optimizer_options` are checked against that optimizer's constructor
  (`describe_optimizer(method)`): a typo in an option fails here, not as a `TypeError` deep in a run.  
- Every parameter of `initial.parameters` needs an entry in `bounds`, because its start value comes  
  from there. `initial.bounds` may only name those parameters and needs `lower < upper`.  
- `bounds.*` need `lower <= default <= upper`; the trigger needs `variance_threshold > 0`,  
  `time_threshold >= 0`, `consecutive_violations >= 1`, `reference_days`, `monitor_days > 0`,
  `factor >= 1`, `z >= 0`.  
- Unknown fields are rejected.  

A failed validation raises `SettingsValidationError` with one readable line per problem, e.g.
`online.optimizer_options for 'nelder_mead': popsize: Extra inputs are not permitted`.

```python
from pyadm1ode_calibration.settings import available_optimizers, describe_optimizer

available_optimizers()
# {'differential_evolution': 'Differential Evolution optimizer.', 'nelder_mead': ..., ...}
describe_optimizer("nm")
# {'name': 'nelder_mead', 'description': 'Nelder-Mead simplex optimizer.',
#  'parameters': {... JSON schema with adaptive, initial_simplex_scale, max_evaluations ...}}
```

The registry behind this lives in `calibration.optimization.optimizer` (`OPTIMIZERS`,
`OPTIMIZER_ALIASES`); a new optimizer is registered there once and shows up everywhere.

## Reading and applying

`read_settings` takes the current values from a `Calibrator`, `InitialCalibrator` or
`OnlineCalibrator`; `apply_settings` puts settings into it. The trigger and the bounds manager are
changed in place, so the online state and anything else that holds them keep working.

```python
from pyadm1ode_calibration import OnlineCalibrator
from pyadm1ode_calibration.settings import apply_settings, read_settings

calibrator = OnlineCalibrator(plant)
settings = read_settings(calibrator)
changed = CalibrationSettings.from_document(
    {**settings.to_document(), "trigger": {"mode": "relative", "reference_days": 5.0}}
)
apply_settings(calibrator, changed)
```

After `apply_settings`, the fit settings are the defaults of every `calibrate` argument that is not
given: a plain `calibrator.calibrate(data)` follows the settings, and an argument given explicitly
wins for that call. `optimizer_options` of the settings are used only while the run uses the
settings' optimizer; a call that switches `method` starts from the options it passes itself.

The `Calibrator` facade accepts `settings=` (and `trigger`, `parameter_bounds`,
`time_varying_feed`) and applies them at once.

Every `CalibrationResult` records the settings it was produced with in `result.settings`: the
`initial` or `online` part with every resolved argument, plus `trigger` for an online run. It
survives `to_json`/`from_json`.

## The service: versions and merge patches

`SettingsService` is the one place where settings change. A change is a JSON merge patch
(RFC 7396): only the fields that change, nested like the settings; `null` removes a field, which
then falls back to its default. Every change is validated, checked against the guards and stored as
a new, complete version with author and reason. Nothing is overwritten; a rollback is a new version
with old content.

```python
from pyadm1ode_calibration.settings import (
    BoundCalibrator, CalibrationSettings, JsonlSettingsStore, SettingsService, read_settings,
)

store = JsonlSettingsStore("settings/plant_a/calibration.jsonl", CalibrationSettings)
service = SettingsService(store, initial=read_settings(calibrator))

service.changes({"online": {"max_iterations": 20}})      # what would change, nothing stored
service.apply({"online": {"max_iterations": 20}, "trigger": {"factor": 2.0}},
              author="tyn", reason="Faster nightly run")  # version 2
service.history()                                        # all versions, oldest first
service.diff(1, 2)                                       # [online.max_iterations: 50 -> 20, ...]
service.rollback(1, author="tyn", reason="Too coarse")   # version 3 with the content of 1
```

`apply(..., expected_version=2)` refuses the change when someone else stored a version in between
(`SettingsConflictError`). `InMemorySettingsStore` serves tests and studies; a database store only
has to implement `versions()`, `latest()` and `append()`.

A patch that changes `method` without giving `optimizer_options` starts from empty options, because
options belong to one optimizer.

### Keeping a calibrator on the newest version

`BoundCalibrator` wraps a calibrator and applies the newest version before `calibrate`,
`check_and_calibrate`, `run_initial_calibration` and `run_online_calibration`; every other attribute
passes through. `versions_used` records the version of every run.

```python
bound = BoundCalibrator(calibrator, service)
result = bound.check_and_calibrate(recent_data)          # syncs first
bound.versions_used                                      # [3]
```

### Guards

The framework can hold guard limits (bounds a change through the API must keep, written in a YAML
file by a developer). This package ships none: the service runs with `Guards.none()` unless you pass
your own.

## What is not a setting

- **The plant**: its layout and ADM1 parameters are configuration of pyadm1 and have their own  
  settings model there (`pyadm1.settings.PlantSettings`).  
- **Measurement data**: input of every call, not a property of the calibrator.  
- **Runtime state**: `OnlineState` (reference deviation, violation count, parameter history) is  
  what the calibrator learned; results, histories and the optimizer objects are outputs. They stay
  plain dataclasses and classes; the settings convert to and from them where needed
  (`TriggerSettings.from_trigger`, `bounds_from_manager`).
