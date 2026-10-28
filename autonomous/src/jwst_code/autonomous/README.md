# Autonomous inspection core

Group 3 owns state, flight mathematics, task rules, NBV, controllers, evaluation and learning here.

- `environment/parameter_settings.py`: shared flight-control names, units, grids, ranges and application.
- `behavior_cloning/automl_settings.py`: BC training choices, validation and TPE sampling helpers.
- `environment/`: physical configuration, task state, maneuver rules and inspection planning.
- `environment/flight_loop.py`: shared episode execution, operator-command boundaries and callback order.
- `environment/viewpoint_goals.py`: batched exported viewpoint goals for GPU BC batches (arrival, dwell, timeout).
- `controllers/`: Scripted, saved PPO and learned BC inference.
- `controllers/guided_scripted_controller.py`: the BC learning teacher, Scripted plus per-row viewpoint guidance.
- `behavior_cloning/workflow.py`: five-stage dispatch and artifact identity; the launcher injects its flight runner.
- `behavior_cloning/p1_automl_search.py`: measured Scripted teacher search and baseline-relative selection.
- `behavior_cloning/p2_collect_demonstrations.py`: varied plans, measured cycle budgets, collection and admission.
- `behavior_cloning/p2_dataset.py`: dense pre-action demonstration recording and verified NPZ loading.
- `behavior_cloning/p3_automl_search.py`: stage 3 dispatch, fixed-split search, pruning and hashed candidate shortlist.
- `behavior_cloning/p3_train.py`: one-model training, relabelled copies, feedback probes and held-out action evaluation.
- `behavior_cloning/expert_relabel.py`: perturbation primitives, memoryless teacher labels and relabelled training copies.
- `behavior_cloning/feedback_probes.py`: fixed feedback-sensitivity probes against the memoryless teacher; publication gate. Per-row gains enter the percentile bands only where the teacher reacts by at least `GAIN_ROW_FLOOR` of the channel reference (2026-10-28).
- `behavior_cloning/p4_dagger.py`: BC rollout labels, frozen held-out splits and sequential corrective retraining.
- `behavior_cloning/p5_validate_flight.py`: paired candidate flights, final untouched assessment (qualified when
  Total inspection passed) and the capability verification status shown beside each BC command.
- `behavior_cloning/p5_region_checks.py`: post-publication region checks of a model on the real component planner.
- `behavior_cloning/bc_model.py`: input contract, derived feature frame, two-head MLP and checkpoint loading.
- `behavior_cloning/flight_cases.py`: shared experiment validation, cases and legal command timing.
- `behavior_cloning/flight_evaluation.py`: shared fixed requirements and measured flight indicators.
- `evaluation/`: all-policy metrics, CSV/manifest recording and common JSON IO.
- `evaluation/artifact_io.py`: atomic metadata, strict training JSON and nullable telemetry values.
- `ppo/`: validated training recipes and owned-process interruption/checkpoint-recovery checks.
- `scenes/`: the Group 3 Simple USD scene.

Task mathematics and phase transitions remain independent of engine and rendering modules. Teacher settings
reuse `interface/run_config.py` and the Group 1 profile; native execution delegates to the
existing launcher. Stages receive execution/artifact services rather than importing CLI modules or the API.
Physics integration and rendering belong to `../interface/isaac/`. Capture settings do not select another
observation pipeline. The runtime remains truth-only; an image-to-state model is future work.

Training weights and demonstration arrays remain in the configured run output, not this source package.
BC starts at learning rate 0.0003 and searches 0.0001-0.001 in 0.0001 increments.

`p3_train.py` is an importable single-candidate trainer; public training commands use `launchers/run_cli.py`.
Shared BC request defaults/validation live in `interface/learning_requests.py`, outside the Dashboard UI.
Reading the collection constants does not load Torch; recovery action execution loads it in the worker.

See the [package overview](../README.md) and [usage](../HOW_TO_USE.md).
