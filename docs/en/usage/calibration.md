# Calibration

## Initial calibration

Run once, on a historical window of stable operation. Seven to thirty days is a usual span.

```python
from pyadm1ode_calibration import InitialCalibrator, MeasurementData

measurements = MeasurementData.from_csv("hist_data.csv")
measurements.remove_outliers(method="zscore", threshold=3.0)
measurements.fill_gaps(method="interpolate", limit=3)

calibrator = InitialCalibrator(plant)
result = calibrator.calibrate(
    measurements=measurements,
    parameters=["k_dis", "k_hyd_ch", "Y_su"],
    objectives=["Q_ch4", "pH"],
    weights={"Q_ch4": 0.8, "pH": 0.2},
    method="differential_evolution",
    validation_split=0.2,
    max_iterations=50,
    population_size=10,
)

print(result.success, result.parameters, result.validation_metrics)
```

`InitialCalibrator` does not write to the plant. Use the `Calibrator` facade for that, or apply the
values yourself.

### Which parameters are worth fitting

```python
sensitivity = calibrator.sensitivity_analysis(result.parameters, measurements)
identifiability = calibrator.identifiability_analysis(
    result.parameters, measurements, correlation_threshold=0.8
)
```

`identifiability_analysis` reports two distinct failures, after Raue et al. 2009:

- **structurally non-identifiable**: the parameter moves no measured output at all, so no amount of  
  data will pin it down. On the example plant `k_dis` is this case, because the substrates enter as
  hydrolysable fractions and disintegration never has a substrate.  
- **practically non-identifiable**: it does move the outputs, but so weakly that the confidence  
  interval stays wider than the estimate itself.

A set can also fail as a set. `analyze_subset` applies the two measures of Brun et al. 2001 in their
order: first each parameter alone, then the **collinearity index** over the survivors. It is 1 when
they act on the outputs in independent directions and grows without bound as they become
interchangeable, and the customary limit is 20.

```python
verdict = calibrator.identifiability_analyzer.analyze_subset(parameters, measurements)
print(verdict.collinearity_index, verdict.reason)
```

Cheaper than finding out afterwards: it costs `2 * len(parameters) + 1` simulations against the
several hundred a global search needs, so `calibrate(..., check_identifiability=True)` runs it first
and warns before the optimizer starts.

## Online recalibration

Trigger thresholds live on `calibrator.trigger`, the step limit is an argument of `calibrate`.

```python
from pyadm1ode_calibration import OnlineCalibrator

calibrator = OnlineCalibrator(plant)
calibrator.trigger.variance_threshold = 0.15     # 15 % relative deviation
calibrator.trigger.time_threshold = 24.0         # hours since the last run
calibrator.trigger.consecutive_violations = 2

needed, reason = calibrator.should_recalibrate(recent_data)
if needed:
    result = calibrator.calibrate(
        measurements=recent_data,
        parameters=["k_hyd_ch"],
        current_parameters={"k_hyd_ch": 2.0},
        max_parameter_change=0.20,               # at most 20 % per run
        method="nelder_mead",
    )
    if result.success:
        calibrator.apply_calibration(result)
```

`should_recalibrate` returns a pair, the decision and the reason for it. Testing the pair itself is
always true.

The trigger fields, the step limit and every other argument of `calibrate` can also be set through
the versioned settings API instead of in code, see [Settings](settings.md).

### Relative drift trigger

The fixed threshold above has to fit the plant and its sensors. The relative mode needs no such
number: the deviation measured **right after a calibration** is the reference, and a recalibration
is due when the deviation later grows well beyond it and stays there.

- **Deviation**: RMSE of measurement minus model, divided by the mean measured value, averaged over  
  the objectives. The RMSE keeps a constant offset, which is what a drifted parameter produces; a
  standard deviation would hide it.  
- **Reference**: every check computes the deviation over the last `monitor_days`. The checks within  
  the first `reference_days` after a calibration are collected; their mean `μ` and scatter `σ` are
  the reference. Until then nothing fires.  
- **Condition**: the deviation exceeds `max(factor · μ, μ + z · σ)` on `consecutive_violations`  
  checks in a row; a check below the threshold resets the count. The second term keeps a very good
  reference from firing on noise alone. "In a row" counts calls of `should_recalibrate`, so check
  about once a day: with hourly checks three violations are three hours, not three days.  
- **After a rejected attempt** (no improvement, parameters kept) the reference stays, and  
  `time_threshold` hours have to pass before the trigger may fire again. After an applied
  calibration the new reference period is always longer than that, so the rule plays no role there.  
- **Time** is read from the data's last timestamp, not from the clock, so the trigger runs on  
  recorded data exactly as it does live.

```python
from pyadm1ode_calibration import OnlineCalibrator
from pyadm1ode_calibration.calibration.methods.online import OnlineCalibrationTrigger

trigger = OnlineCalibrationTrigger(
    mode="relative",
    reference_days=7.0,      # checks in the first week after a calibration form the reference
    monitor_days=2.0,        # deviation of the last two days is what gets compared
    factor=1.5,              # ... and may grow to 1.5 times the reference
    z=3.0,                   # or to 3 reference scatters above it, whichever is larger
    consecutive_violations=3,
    time_threshold=24.0,
)
calibrator = OnlineCalibrator(plant, trigger=trigger)

# once per new batch of data
result = calibrator.check_and_calibrate(
    recent_data,
    parameters=["k_hyd_ch"],
    objectives=["Q_gas"],
    current_parameters={"k_hyd_ch": 2.0},
    time_window=2,                           # fit the same window the trigger watched
    max_parameter_change=0.20,
)
if result is None:
    pass                                     # nothing triggered
elif result.success:
    pass                                     # applied; the reference starts over
else:
    print(result.message)                    # rejected: no improvement, parameters kept
```

`check_and_calibrate` applies a result only when the deviation on the fitted window got smaller
(`require_improvement=True`); a rejected attempt keeps the parameters and the reference, but counts
for `time_threshold`. `result.validation_metrics` carries `deviation_before` and `deviation_after`,
`calibrator.state.deviation_history` every check.

The simulation starts from the state of the plant object, so that state must match the start of the
monitored window. Live, that is the twin that runs alongside the plant. In a replay with saved states,
rebuild the calibrator on the saved copy and hand over `trigger` and `state`, then call
`should_recalibrate` and `calibrate` separately with the right copy each; notebook 06 does that.

## Validation

With a `validation_split`, metrics for the held-out part land in `result.validation_metrics`:

- **RMSE**, **MAE**: absolute error  
- **R2**: coefficient of determination  
- **NSE**: Nash-Sutcliffe efficiency  
- **PBIAS**: systematic over- or underprediction  

`CalibrationValidator` adds residual diagnostics: normality, autocorrelation and heteroscedasticity.
