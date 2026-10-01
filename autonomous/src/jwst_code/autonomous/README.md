# Autonomous inspection core

Group 3 owns state, flight mathematics, task rules, NBV, controllers, evaluation and BC here.

- `environment/parameter_settings.py`: shared flight-control names, units, grids, ranges and application.
- `behavior_cloning/automl_settings.py`: BC training choices, validation and TPE sampling helpers.
- `environment/`: physical configuration, task state, maneuver rules and inspection planning.
- `controllers/`: Scripted, saved PPO and learned BC inference.
- `behavior_cloning/workflow.py`: four-stage dispatch, artifact identity and native execution services.
- `behavior_cloning/p1_automl_search.py`: measured Scripted teacher search and baseline-relative selection.
- `behavior_cloning/p2_collect_demonstrations.py`: varied plans, measured cycle budgets, collection and admission.
- `behavior_cloning/p2_dataset.py`: dense pre-action demonstration recording and verified NPZ loading.
- `behavior_cloning/p3_automl_search.py`: stage 3 dispatch, fixed-split search, pruning and hashed candidate shortlist.
- `behavior_cloning/p3_train.py`: one-model training, prepared data and held-out action evaluation.
- `behavior_cloning/p4_validate_flight.py`: paired candidate flights and final untouched assessment.
- `behavior_cloning/bc_model.py`: shared numerical input encoding, MLP and checkpoint loading.
- `behavior_cloning/flight_cases.py`: shared experiment validation, cases and legal command timing.
- `behavior_cloning/flight_evaluation.py`: shared fixed requirements and measured flight indicators.
- `evaluation/`: all-policy metrics, CSV/manifest recording and common JSON IO.
- `scenes/`: the Group 3 Simple USD scene.

Task mathematics and phase transitions remain independent of engine and rendering modules. Teacher settings
reuse the existing Dashboard configuration validator and Group 1 profile; native execution delegates to the
existing launcher. Stages receive execution/artifact services rather than importing CLI modules or the API.
Physics integration and rendering belong to `../interface/isaac/`. Capture settings do not select another
observation pipeline. The runtime remains truth-only; an image-to-state model is future work.

Training weights and demonstration arrays remain in the configured run output, not this source package.
BC starts at learning rate 0.0003 and searches 0.0001-0.001 in 0.0001 increments.

See the [package overview](../README.md) and [usage](../HOW_TO_USE.md).
