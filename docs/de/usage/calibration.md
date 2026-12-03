# Kalibrierung

## Initialkalibrierung

Einmalig auf einem historischen Zeitfenster stabilen Betriebs. Üblich sind sieben bis dreißig Tage.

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

`InitialCalibrator` schreibt nicht in das Anlagenmodell. Dafür die Fassade `Calibrator` verwenden
oder die Werte selbst setzen.

### Welche Parameter sich lohnen

```python
sensitivity = calibrator.sensitivity_analysis(result.parameters, measurements)
identifiability = calibrator.identifiability_analysis(
    result.parameters, measurements, correlation_threshold=0.8
)
```

`identifiability_analysis` unterscheidet nach Raue et al. 2009 zwei Arten des Scheiterns:

- **strukturell nicht identifizierbar**: Der Parameter bewegt keinen Messkanal, keine Datenmenge  
  ändert daran etwas. Auf der Beispielanlage trifft das `k_dis`, denn die Substrate treten als
  hydrolysierbare Fraktionen ein, die Desintegration hat also nie ein Substrat.  
- **praktisch nicht identifizierbar**: Er bewegt die Ausgänge, aber so schwach, dass das  
  Konfidenzintervall breiter bleibt als der Schätzwert selbst.

Ein Satz kann auch als Satz scheitern. `analyze_subset` wendet die beiden Maße von Brun et al. 2001
in ihrer Reihenfolge an: erst jeden Parameter für sich, dann den **Kollinearitätsindex** über die
Überlebenden. Er ist 1, wenn die Parameter in unabhängige Richtungen auf die Ausgänge wirken, und
wächst unbeschränkt, je austauschbarer sie werden. Die übliche Grenze liegt bei 20.

```python
verdict = calibrator.identifiability_analyzer.analyze_subset(parameters, measurements)
print(verdict.collinearity_index, verdict.reason)
```

Günstiger, als es hinterher zu merken: der Test kostet `2 * len(parameters) + 1` Simulationen
gegenüber den mehreren hundert einer globalen Suche. `calibrate(..., check_identifiability=True)`
führt ihn deshalb vorab aus und warnt, bevor der Optimierer startet.

## Online-Rekalibrierung

Die Auslöseschwellen liegen auf `calibrator.trigger`, die Schrittbegrenzung ist ein Argument von
`calibrate`.

```python
from pyadm1ode_calibration import OnlineCalibrator

calibrator = OnlineCalibrator(plant)
calibrator.trigger.variance_threshold = 0.15     # 15 % relative Abweichung
calibrator.trigger.time_threshold = 24.0         # Stunden seit dem letzten Lauf
calibrator.trigger.consecutive_violations = 2

needed, reason = calibrator.should_recalibrate(recent_data)
if needed:
    result = calibrator.calibrate(
        measurements=recent_data,
        parameters=["k_hyd_ch"],
        current_parameters={"k_hyd_ch": 2.0},
        max_parameter_change=0.20,               # höchstens 20 % je Lauf
        method="nelder_mead",
    )
    if result.success:
        calibrator.apply_calibration(result)
```

`should_recalibrate` liefert ein Paar, die Entscheidung und deren Begründung. Das Paar selbst
abzufragen ist immer wahr.

Die Trigger-Felder, die Schrittbegrenzung und jedes andere Argument von `calibrate` lassen sich statt
im Code auch über die versionierte Einstellungs-API setzen, siehe [Einstellungen](settings.md).

### Relativer Drift-Trigger

Die feste Schwelle oben muss zur Anlage und ihren Sensoren passen. Der relative Modus braucht keine
solche Zahl: Die Abweichung **direkt nach einer Kalibrierung** ist die Referenz, und eine
Rekalibrierung ist fällig, wenn die Abweichung später deutlich darüber liegt und dort bleibt.

- **Abweichung**: RMSE von Messung minus Modell, geteilt durch den Mittelwert der Messung, gemittelt  
  über die Zielgrößen. Der RMSE behält einen konstanten Offset, und genau so zeigt sich ein
  verstellter Parameter; eine Standardabweichung würde ihn verstecken.  
- **Referenz**: Jede Prüfung berechnet die Abweichung über die letzten `monitor_days`. Die Prüfungen  
  in den ersten `reference_days` nach einer Kalibrierung werden gesammelt; ihr Mittel `μ` und ihre
  Streuung `σ` sind die Referenz. Bis dahin löst nichts aus.  
- **Bedingung**: Die Abweichung liegt bei `consecutive_violations` Prüfungen in Folge über  
  `max(factor · μ, μ + z · σ)`; eine Prüfung darunter setzt den Zähler zurück. Der zweite Term
  verhindert, dass eine sehr gute Referenz schon bei Rauschen auslöst. „In Folge“ zählt Aufrufe von
  `should_recalibrate`, also etwa einmal am Tag prüfen: Bei stündlichen Prüfungen wären drei
  Verstöße drei Stunden, nicht drei Tage.  
- **Nach einem verworfenen Versuch** (keine Verbesserung, Parameter bleiben) bleibt die Referenz  
  stehen, und erst nach `time_threshold` Stunden darf der Trigger wieder auslösen. Nach einer
  übernommenen Kalibrierung ist die neue Referenzphase immer länger, dort spielt die Regel keine
  Rolle.  
- **Zeit** kommt aus dem letzten Zeitstempel der Daten, nicht von der Uhr. So läuft der Trigger auf  
  aufgezeichneten Daten genauso wie im Betrieb.

```python
from pyadm1ode_calibration import OnlineCalibrator
from pyadm1ode_calibration.calibration.methods.online import OnlineCalibrationTrigger

trigger = OnlineCalibrationTrigger(
    mode="relative",
    reference_days=7.0,      # Prüfungen der ersten Woche nach einer Kalibrierung bilden die Referenz
    monitor_days=2.0,        # verglichen wird die Abweichung der letzten zwei Tage
    factor=1.5,              # ... sie darf auf das 1,5-Fache der Referenz wachsen
    z=3.0,                   # oder auf 3 Streuungen darüber, je nachdem, was größer ist
    consecutive_violations=3,
    time_threshold=24.0,
)
calibrator = OnlineCalibrator(plant, trigger=trigger)

# einmal je neuem Datenpaket
result = calibrator.check_and_calibrate(
    recent_data,
    parameters=["k_hyd_ch"],
    objectives=["Q_gas"],
    current_parameters={"k_hyd_ch": 2.0},
    time_window=2,                           # dasselbe Fenster fitten, das der Trigger beobachtet hat
    max_parameter_change=0.20,
)
if result is None:
    pass                                     # nichts ausgelöst
elif result.success:
    pass                                     # übernommen; die Referenz beginnt neu
else:
    print(result.message)                    # verworfen: keine Verbesserung, Parameter bleiben
```

`check_and_calibrate` übernimmt ein Ergebnis nur, wenn die Abweichung auf dem gefitteten Fenster
kleiner geworden ist (`require_improvement=True`). Ein verworfener Versuch behält Parameter und
Referenz, zählt aber für `time_threshold`. `result.validation_metrics` enthält `deviation_before`
und `deviation_after`, `calibrator.state.deviation_history` jede Prüfung.

Die Simulation startet vom Zustand des Anlagenobjekts, dieser Zustand muss also zum Beginn des
beobachteten Fensters passen. Im Betrieb ist das der Zwilling, der neben der Anlage mitläuft. Bei
einer Wiederholung auf gespeicherten Zuständen baut man den Kalibrierer auf der gespeicherten Kopie
neu und gibt `trigger` und `state` mit; `should_recalibrate` und `calibrate` werden dann getrennt mit
der jeweils passenden Kopie aufgerufen. Notebook 06 macht das vor.

## Validierung

Mit einem `validation_split` landen die Kennzahlen des zurückgehaltenen Teils in
`result.validation_metrics`:

- **RMSE**, **MAE**: absoluter Fehler  
- **R2**: Bestimmtheitsmaß  
- **NSE**: Nash-Sutcliffe-Effizienz  
- **PBIAS**: systematische Über- oder Unterschätzung  

`CalibrationValidator` ergänzt Residuendiagnostik: Normalität, Autokorrelation und
Heteroskedastizität.
