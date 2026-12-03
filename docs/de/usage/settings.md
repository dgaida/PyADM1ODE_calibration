# Einstellungen über eine API

Alles, was ein Betreiber oder ein Dienst oberhalb dieses Pakets an einem laufenden Kalibrierer
ändern darf, ist ein Pydantic-Modell, `CalibrationSettings`. Es validiert, wandelt nach und von JSON
und beschreibt sich selbst mit einem JSON-Schema, sodass eine REST- oder MCP-Schicht es direkt
anbieten kann. Dasselbe Framework (`pyadm1.settings`) nutzt jedes PyADM1ODE-Paket; nur das Modell
ist ein anderes.

```python
from pyadm1ode_calibration.settings import CalibrationSettings

settings = CalibrationSettings()            # die eingebauten Vorgaben
settings.to_document()                      # JSON-kompatibles Dict
CalibrationSettings.describe()              # JSON-Schema mit einer Beschreibung je Feld
```

## Das Modell

| Teil | Klasse | Inhalt |
|------|--------|--------|
| `initial` | `InitialCalibrationSettings` | Argumente von `InitialCalibrator.calibrate`: `parameters`, `objectives`, `weights`, `method`, `optimizer_options`, `bounds` (Suchbereich je Parameter), `validation_split`, `max_iterations`, `population_size`, `tolerance`, `sensitivity_analysis`, `use_constraints`, `check_identifiability`, `error_metric`, `normalize` |
| `online` | `OnlineCalibrationSettings` | Argumente von `OnlineCalibrator.calibrate` und `check_and_calibrate`: `parameters`, `objectives`, `weights`, `method`, `optimizer_options`, `max_iterations`, `time_window`, `max_parameter_change`, `use_constraints`, `require_improvement`, `error_metric`, `normalize` |
| `trigger` | `TriggerSettings` | jedes Feld von `OnlineCalibrationTrigger`: `enabled`, `mode`, `variance_threshold`, `time_threshold`, `consecutive_violations`, `reference_days`, `monitor_days`, `factor`, `z` |
| `bounds` | `dict[str, BoundSettings]` | physikalischer Bereich und Startwert je Parameter: `lower`, `upper`, `default`, `bound_type`, `penalty_weight`, `substrate_dependent`, `description`, `unit`; voreingestellt die Literaturwerte von `create_default_bounds()` |

Die Vorgaben sind genau die Vorgaben der Kalibrierer, ein leeres Dokument heißt also „wie bisher".
Die Validierung geht über Typen hinaus:

- `objectives` müssen Ausgabekanäle des Simulators sein (`available_channels()`, dazu  
  `stored_<digester_id>` für den Gasspeicher), `weights` dürfen nur Zielgrößen nennen.  
- `method` muss ein registrierter Optimierer oder Alias sein (`available_optimizers()`), und  
  `optimizer_options` werden gegen den Konstruktor dieses Optimierers geprüft
  (`describe_optimizer(method)`): ein Tippfehler in einer Option scheitert hier, nicht als
  `TypeError` tief in einem Lauf.  
- Jeder Parameter in `initial.parameters` braucht einen Eintrag in `bounds`, denn daher kommt sein  
  Startwert. `initial.bounds` darf nur diese Parameter nennen und braucht `lower < upper`.  
- `bounds.*` brauchen `lower <= default <= upper`; der Trigger braucht `variance_threshold > 0`,  
  `time_threshold >= 0`, `consecutive_violations >= 1`, `reference_days`, `monitor_days > 0`,
  `factor >= 1`, `z >= 0`.  
- Unbekannte Felder werden abgelehnt.  

Eine fehlgeschlagene Validierung wirft `SettingsValidationError` mit einer lesbaren Zeile je
Problem, z. B. `online.optimizer_options for 'nelder_mead': popsize: Extra inputs are not permitted`.

```python
from pyadm1ode_calibration.settings import available_optimizers, describe_optimizer

available_optimizers()
# {'differential_evolution': 'Differential Evolution optimizer.', 'nelder_mead': ..., ...}
describe_optimizer("nm")
# {'name': 'nelder_mead', 'description': 'Nelder-Mead simplex optimizer.',
#  'parameters': {... JSON-Schema mit adaptive, initial_simplex_scale, max_evaluations ...}}
```

Die Registrierung dahinter liegt in `calibration.optimization.optimizer` (`OPTIMIZERS`,
`OPTIMIZER_ALIASES`); ein neuer Optimierer wird dort einmal eingetragen und erscheint überall.

## Lesen und Anwenden

`read_settings` liest die aktuellen Werte aus einem `Calibrator`, `InitialCalibrator` oder
`OnlineCalibrator`; `apply_settings` schreibt Einstellungen hinein. Trigger und Grenzen-Manager
werden an Ort und Stelle geändert, sodass der Online-Zustand und alles andere, was sie hält, weiter
funktioniert.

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

Nach `apply_settings` sind die Fit-Einstellungen die Vorgaben für jedes nicht angegebene Argument
von `calibrate`: ein schlichtes `calibrator.calibrate(data)` folgt den Einstellungen, ein explizit
übergebenes Argument gewinnt für diesen Aufruf. `optimizer_options` der Einstellungen gelten nur,
solange der Lauf den Optimierer der Einstellungen nutzt; ein Aufruf, der `method` wechselt, startet
mit den Optionen, die er selbst übergibt.

Die Fassade `Calibrator` nimmt `settings=` (sowie `trigger`, `parameter_bounds`,
`time_varying_feed`) an und wendet sie sofort an.

Jedes `CalibrationResult` hält in `result.settings` fest, mit welchen Einstellungen es entstand: den
Teil `initial` bzw. `online` mit jedem aufgelösten Argument, bei einem Online-Lauf dazu `trigger`.
Das überlebt `to_json`/`from_json`.

## Der Service: Versionen und Merge-Patches

`SettingsService` ist die eine Stelle, an der sich Einstellungen ändern. Eine Änderung ist ein
JSON-Merge-Patch (RFC 7396): nur die Felder, die sich ändern, verschachtelt wie die Einstellungen;
`null` entfernt ein Feld, das dann auf seine Vorgabe zurückfällt. Jede Änderung wird validiert,
gegen die Guards geprüft und als neue, vollständige Version mit Autor und Grund gespeichert. Nichts
wird überschrieben; ein Rollback ist eine neue Version mit altem Inhalt.

```python
from pyadm1ode_calibration.settings import (
    BoundCalibrator, CalibrationSettings, JsonlSettingsStore, SettingsService, read_settings,
)

store = JsonlSettingsStore("settings/plant_a/calibration.jsonl", CalibrationSettings)
service = SettingsService(store, initial=read_settings(calibrator))

service.changes({"online": {"max_iterations": 20}})      # was sich ändern würde, nichts gespeichert
service.apply({"online": {"max_iterations": 20}, "trigger": {"factor": 2.0}},
              author="tyn", reason="Schnellerer Nachtlauf")  # Version 2
service.history()                                        # alle Versionen, älteste zuerst
service.diff(1, 2)                                       # [online.max_iterations: 50 -> 20, ...]
service.rollback(1, author="tyn", reason="Zu grob")      # Version 3 mit dem Inhalt von 1
```

`apply(..., expected_version=2)` lehnt die Änderung ab, wenn jemand anderes zwischenzeitlich eine
Version gespeichert hat (`SettingsConflictError`). `InMemorySettingsStore` dient Tests und Studien;
ein Datenbank-Store muss nur `versions()`, `latest()` und `append()` implementieren.

Ein Patch, der `method` ändert, ohne `optimizer_options` mitzugeben, startet mit leeren Optionen,
denn Optionen gehören zu einem Optimierer.

### Einen Kalibrierer auf der neuesten Version halten

`BoundCalibrator` umhüllt einen Kalibrierer und wendet vor `calibrate`, `check_and_calibrate`,
`run_initial_calibration` und `run_online_calibration` die neueste Version an; jedes andere
Attribut wird durchgereicht. `versions_used` protokolliert die Version jedes Laufs.

```python
bound = BoundCalibrator(calibrator, service)
result = bound.check_and_calibrate(recent_data)          # synchronisiert zuerst
bound.versions_used                                      # [3]
```

### Guards

Das Framework kann Guard-Grenzen halten (Schranken, die eine Änderung über die API einhalten muss,
von einem Entwickler in einer YAML-Datei geschrieben). Dieses Paket liefert keine mit: Der Service
läuft mit `Guards.none()`, sofern man keine eigenen übergibt.

## Was keine Einstellung ist

- **Die Anlage**: ihr Aufbau und ihre ADM1-Parameter sind Konfiguration von pyadm1 und haben dort  
  ihr eigenes Einstellungsmodell (`pyadm1.settings.PlantSettings`).  
- **Messdaten**: Eingabe jedes Aufrufs, keine Eigenschaft des Kalibrierers.  
- **Laufzeitzustand**: `OnlineState` (Referenzabweichung, Verletzungszähler, Parameterhistorie)  
  ist das, was der Kalibrierer gelernt hat; Ergebnisse, Historien und die Optimierer-Objekte sind
  Ausgaben. Sie bleiben gewöhnliche Dataclasses und Klassen; die Einstellungen wandeln nach und von
  ihnen, wo nötig (`TriggerSettings.from_trigger`, `bounds_from_manager`).
