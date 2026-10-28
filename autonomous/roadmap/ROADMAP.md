# Group 3 roadmap cards (the words behind the roadmap page; edit here, the page follows)

**Purpose.** One page the team can read in a few minutes that says, in plain words, what we have already built, what is missing, what we give to and need from Group 1 and Group 2, and how we iterate toward the final product. Every statement points at something a teammate or their agent can open.

**How to read a path.**
- A path like `qualify/README.md` is inside `autonomous/src/jwst_code/` of the team repository on gitlab.com (`main` at `ccdabe6` on 2026-10-19; the page's links open it). On the workstation the same tree is `/data/groups/autonomous/jwst_inspect/autonomous/src/jwst_code/`.
- A path starting `autonomous/` without the jwst_code part is at the repository root, for example `autonomous/src/r2p_harness/README.md`.
- A path starting `/data/` is on the workstation, readable by every `jwst` account unless noted.
- `#NN` is an issue on the team repository's GitLab board. Branches on the NVIDIA fork (nvidia-harvard/jwst_inspect-autonomous on gitlab.com) are named in full.
- "Option A" and "Option B" name the two routes, as the sponsor and the weekly reports use them: Option A is vision-based navigation (the robot flies on a position estimated from the camera picture); Option B is the robot keeping its flight as it is (on the simulator's exact position, nothing in the flight code changes) while Group 2's model scores what the camera saw, matched to where the robot was. The two image delivery formats of our capture tool are written "delivery format A" (frames with camera pose labels) and "delivery format B" (frames with ground-truth masks), never "Option". "Masks in the loop" is our own middle step and keeps its plain name.
- "Rasterized" is the group's word for the cheap render arm (the page also says "fast render"; older records say "real-time"): Isaac's real-time RTX mode, few rays plus a denoiser. "Path-traced" is the slow arm at 128 samples per pixel that follows the light fully, used as the comparison point. Same moments, two drawings; the page measures how much performance changes between them.
- "The floor" is the scripted brain's measured score on 100 seeds (coverage, zero safety violations, every abort completed). A learned brain "meets the floor" when it matches those numbers on seeds it never saw.
- "Pickable today" means nothing upstream blocks the card.
- "Next up" marks the cards that serve the agreed order, Option B first: pick these before anything else.
- "Done <date>" in a card's heading clears the card: the page stamps it, moves it to the end of its stage and keeps its evidence path. A card is done when the repository or a published artifact covers what the card asks for, and the card cites it. Whoever finishes a card edits that one line.
- Every card carries a `*Who:*` line. While it is empty the page shows nothing for it; once it names people, the card shows them with the date the line last changed, and the floating panel at the bottom right lists who is on what. To claim or join a card, press its +: copy the line the dialog builds from your name, then press the green button, which opens this file in GitLab's editor on that card's Who line; paste over the line, commit to `roadmap`, and the page rebuilds itself within a few minutes. The board issue stays the formal assignment; say so in the group chat as before.

---

## The problem we need to solve together

1. *Today:* **Our robot flies with the answer key open.** To choose its next move it needs two answers: where am I relative to the telescope, and which part am I looking at. Today the simulator hands it both, perfectly (`launchers/run_autonomous.py` line 41, `OBSERVATION_SOURCES = ("truth",)`). This is also how Option B flies: nothing in the flight code changes.
2. *The ask:* **The sponsor asked for Option A: replace the answer key with a model that turns the camera picture into position and pointing.** Our launcher has an empty observation socket for that model, the adapter file `interface/group2/group2_adapter.py`, built for one kind of answer: position, pointing and speed. Today the flight script refuses to use it and says why (`sbatch/run_webrtc.sh` lines 108–111). We deliver Option B first; Option A comes after.
3. *What Group 2 built:* **A model that labels components in a picture, not one that measures position.** Group 2's segmentation model (release `scene_v2_deeplab_20261015`) says which telescope component is in each pixel. It is strong on mirror and sunshield, and its model card lists solar array, antenna and sensor as not yet supported because they are unlit in the training frames (`/data/groups/benchmark/records/g2_v2_deeplab_package_20261015/model_card.md`).
4. *The mismatch:* **Masks are not a position, and the first position model was only announced on 2026-10-20.** The observation socket expects position, pointing and speed (`interface/group2/group2_adapter.py`); Group 2's segmentation model answers with per-pixel component masks (`/data/groups/benchmark/records/g2_v2_deeplab_package_20261015/model_card.md`). No position model exists on either side; the first attempt at one, inside the PPO package, was announced on 2026-10-20 (card 1.2). Until one exists the flight script refuses the socket (`sbatch/run_webrtc.sh` lines 108–111).
5. *What is at stake:* **The R2P study measures perception first; navigation waits for a picture-reading brain in the shared runtime.** Option B gives the perception gap along our flight path now: Group 2's DeepLabV3 scored on what the camera saw, matched to where the robot was. The navigation gap needs a brain that reads the picture flying inside the runtime. We have one: our own PPO already takes image-derived inputs for its decisions, on the fork and not yet on main, and its merge is ours (card 1.2); Group 2's DeepLabV3 behind our live wrapper (card 2.2) is the second route. Measuring the gap is ours either way; what is still open is the step after Option B, question 3 below.

*What we need:* One team decision.

**What is already planned: Option B first, then Option A.** Option B (the robot keeps flying on the simulator's exact position, nothing in the flight code changes; Group 2's model scores what the camera saw, each score matched to where the robot was along the flight) is what we deliver first. We will attempt Option A on top of B's results once we are satisfied with Option B's performance. Why this order: the workstation's shared GPU, compute and storage are limited and contested (one card shared as 32 slices, six per member; by Slurm's own accounting the admin account has used 61 % of the hours allocated on that card since August 1, while a separate admin GPU pool exists; the root disk full on 2026-10-26), so the GPU hours an Option A model needs are not realistic in the time left; and Option B meets the objectives of the plan the team agreed over the summer, the same policy and seeds flown under both renderers with the gap reported per metric (`autonomous/src/r2p_harness/README.md`). Alongside, we merge our PPO into the shared runtime (cards 2.5, 1.2) and fly it under both renderers.

- **When we turn to Option A, who builds the position model?** Option A needs a model that looks at the camera picture and estimates where the robot is and which way it points; no such model exists yet on either side. Group 2 could train it on our delivery-format-A frames, which come with position labels. Or it could be the next step of our own PPO work (card 1.2), whose report of 2026-10-20 announced exactly this. Nothing starts until Option B has delivered.
- **Should the robot use Group 2's masks to decide what it has already inspected?** The robot keeps the simulator's exact position, but instead of the simulator's own labels it uses Group 2's predicted masks to judge which parts it has seen. Cheaper than the camera-position model, and the renderer can then change where the robot flies next.
- **After Option B, what is the next closed-loop step?** Option B itself needs Group 2's scores and predicted masks on our saved pictures, and nothing in the flight code. Masks in the loop, our own middle step, is the cheaper next step: the robot keeps the simulator's exact position but decides what it has inspected from Group 2's masks, so it needs their model behind our live wrapper (card 2.2) and lets the renderer change where the robot flies next. Straight to Option A is the harder challenge: a position model that does not exist yet, built by Group 2 or by us (question 1), whose every error feeds straight back into the flight. "Neither yet" is a real answer: it means our PPO alone for now.

## Scoreboard

How well Group 2's recommended checkpoint recognises the three core components (mirror, sunshield, bus), as a mean intersection-over-union from 0 to 1. Every tile names the model first, then whose pictures and which render: the first is Group 2's DeepLabV3 at home on its own test pictures (the bar to reach); the second and third are the same checkpoint away from home, on our flight pictures under each renderer. The page below draws these from Group 2's `summary.json` files, so the numbers move when they publish a new scoring record. The fourth tile is the team's own DeepLabV3+ fine-tuned on our views, scored on the same 1,100 pairs by the benchmark package (`/data/scratch/hzhang/jwst_output/G2_model_output/eval/comparison.csv`, 2026-10-24); the tile shows its fast-render score; path-traced is 0.85.

| | Group 2's DeepLabV3, their own test pictures | Group 2's DeepLabV3, our flight pictures, fast render | Group 2's DeepLabV3, our flight pictures, path-traced render | Our fine-tuned DeepLabV3+, our flight pictures, fast render (path-traced 0.85) |
| --- | --- | --- | --- | --- |
| Core components, recommended checkpoint (Tier 2, seed 1) | 0.84 | 0.35 | 0.38 | 0.86 |

Sources: `/data/groups/benchmark/records/g2_v2_deeplab_package_20261015/release.json` (test split); `/data/groups/benchmark/records/g2_flight_captures_optionB_aspect_23062/flight_eval_aspect/summary.json` (our views, 1,100 pairs, frames resized to 1920×1600, 2026-10-19). Group 2's first scoring of the same frames at 1920×1080 (`…/g2_flight_captures_optionB_22900/flight_eval/summary.json`) gives 0.36 and 0.39; the page shows the latest record and keeps every reading in its history.

## Notes behind the numbers

*Who does what:*

1. **Group 1 builds the track.** The telescope model and its lighting: the scenery.
2. **Group 2 builds the eyes.** Their model looks at a camera picture and says which part of the telescope is in each pixel. That is all it does today; it does not say where the car is.
3. **We build the car, the drivers and the test.** The car is the flight code. The drivers are three brains: scripted, BC and PPO. The test is ours too: fly the same route in two kinds of weather, the cheap fast render and the realistic path-traced render, and measure how much changes. That measurement is the R2P gap.
4. **The pictures flow from us to them.** Every flight renders camera frames, and the simulator writes the perfect answer for each one: which pixel is which component. Group 2 train and test their eyes on those. The 1,100 pairs they scored came from five flights they ran with our own command-line tool (`/data/groups/benchmark/runs/option_b_updated_lighting_seeds_50_54_20261017/`). What flows back is a trained model, its scores and, when asked, its predicted masks.
5. **PPO and BC do not use Group 2's eyes today.** BC copies the scripted driver from the simulator's numbers, no pictures at all. PPO on main drives on the simulator's numbers too. PPO on the fork looks at pictures through its own small eyes, a recogniser trained inside that package, not Group 2's model.
6. **What Group 2 is for.** The day the car drives on what it sees instead of on a flawless GPS. Stage 2 is how to connect eyes to driver: let the planner judge what it has inspected from Group 2's masks, or later let a model estimate position from the picture. Until a brain reads the picture inside the shared code, the weather cannot change how the car drives, and the only gap we can measure is how well the eyes see in each weather.
7. **One lap of the loop.** We fly and record pictures with the answers attached. They train or retrain their eyes and score them. The scores show where the eyes fail, by component, view and render: the bus is never recognised, and the fast render blacks out a fifth of the sunshield. We send those pictures back; a scenery cause goes to Group 1 through Group 2. Better eyes come back; once the joint exists we plug them in, fly both weathers and measure the gap again.
8. **In one sentence.** We make the car, the drivers, the pictures and the test; Group 2 make the eyes from our pictures; the loop is pictures out, eyes back, failures out, better eyes back; and the R2P gap is our measurement of how much the weather changes what the eyes see and, once connected, what the car does.

*The problem, exactly:*

1. **Every tenth of a second the physics engine writes thirteen numbers.** Where the inspector is relative to the telescope (3), which way it points (4), how fast it moves (3), how fast it turns (3). Named in `interface/group2/group2_adapter.py` as `position_m`, `quaternion_xyzw`, `linear_velocity_mps`, `angular_velocity_radps`. This is the observation, the answer key.
2. **The controller plans from those numbers.** `autonomous/controllers/scripted_controller.py` takes the position out of the observation and decides the next thrust. The regional planner (`autonomous/environment/segment_nbv_planner.py`) credits coverage by casting rays from the true position against the telescope's labelled 3D triangles. No picture is read during a flight.
3. **The camera is a passenger.** Every tenth step two pictures and a ground-truth mask are rendered and saved for Group 2 and for scoring afterwards. The flag that decides where the thirteen numbers come from is `--observation-source` in `launchers/run_autonomous.py`, and its only allowed value is `truth`.
4. **We expected two more values.** `group2_rt` and `group2_pt`: at each step the picture would go to a Group 2 model that returns the same thirteen numbers, and the controller would run on those. The adapter demands those four fields, finite, plus a confidence and a schema version, and rejects anything else. `sbatch/run_webrtc.sh` refuses both values today.
5. **What exists today is a different kind of model.** Group 2's segmentation model takes one picture in and gives one picture out, every pixel labelled 0 to 8 by component. It carries none of the four fields, so the adapter cannot accept it as it stands. Both sides built to the plan they had.
6. **The PPO package runs on its own runner, and its brain already reads the picture.** Motion uses the simulator's true numbers, but its decisions take image-derived inputs: an image-feature state and a predicted-foreground mask from its own recogniser (`autonomous/src/ppo_unet_campaign/ppo/README.md`). Swapping the input render changed 9 to 30 of 127 proposed actions in its replay (`autonomous/docs/ppo_unet_campaign/README.md`), so it is a brain the renderer can affect. It lives outside the shared launcher. Its announced next model returns position and pointing: seven of the thirteen numbers, no velocities, so the adapter as written would reject it too until the adapter changes or the simulator supplies the velocities.
7. **So the problem is one file.** Three pieces built to three interfaces, and the interface file has not been touched since it was written. Until a picture-reading brain runs inside the shared runtime, the camera stays a passenger there, the R2P harness's closed-loop mode stays refused, and R2P on main can only report what Group 2's model recognises, not what the robot does. Two ways in, both ours to drive: merge our PPO (cards 1.2, 2.5), or wire a model behind the socket (card 2.3).

*Their test images:*

1. **Group 2's own dataset.** About 10,000 rendered frames of the scene from Group 2's rendering pipeline, drawn with the fast (rasterized) renderer, no lighting or material variation. 1,480 of them are held out as the test split (`/data/groups/benchmark/records/g2_v2_deeplab_package_20261015/release.json`).
2. **The same world Group 2's model learned in.** The test split comes from the same renders Group 2's model was trained on, so this is the score in familiar conditions.
3. **Why it is the bar.** Group 2's own floor is 0.60 on these frames; the recommended checkpoint reaches 0.84. Our flight views are measured with the same yardstick, which is what makes the two right-hand cards comparable.

*How our frames were scored:*

1. **Two drawings of every moment.** At each capture step the simulator draws the same camera view twice: the rasterized arm (the fast render: Isaac's real-time RTX mode, about 0.6 s a frame) and the path-traced arm (128 samples per pixel, about 9.7 s a frame, the slow render that follows the light fully, used as the comparison point). The simulator also saves the true component mask for that moment.
2. **Where the score comes from.** Group 2 ran their segmentation model on each of our frames and compared the mask it predicted with the true mask saved beside the picture. The overlap between the two, averaged over mirror, sunshield and bus, is the score on the card; the numbers are in `/data/groups/benchmark/records/g2_flight_captures_optionB_aspect_23062/flight_eval_aspect/summary.json`.
3. **What the fast render leaves out.** The question is how much recognition, and later navigation, changes between the two renders, and why. The telescope is mostly mirror and foil, so what the camera sees is reflections and bounced light. The fast render traces few rays and drops most of the bounced light, so parts of the foil come out nearly black in the frame. A black pixel carries no information: a fifth of sunshield pixels in our fast-render frames, against almost none in the path-traced ones.
4. **How that becomes a lower score.** Where there is no information, Group 2's DeepLabV3 has nothing to recognise, so it misses more of the sunshield in fast-render frames. That is why the fast-render card reads 0.35 and the path-traced card 0.38: the same model, the same moments, less information in the picture. That difference is the R2P question in one number: what the cheap render costs the recogniser.
5. **Two sizes.** Our camera frames are 2464×2056; Group 2's model expects 1920×1080, so every frame is resized before scoring.
6. **Two scorings of the same frames.** Group 2 scored the 1,100 frames once squeezed to 1920×1080, and once at 1920×1600, which keeps our picture's shape better (`/data/groups/benchmark/records/g2_flight_captures_optionB_aspect_23062/flight_eval_aspect/report.md`).
7. **Does the resize matter?** The results differed by 0.01 at most. The resize method does not change the story. Both scorings are in the readings table under the score cards; the cards show the newer one.

*Our fine-tuned DeepLabV3+:*

1. **What it is.** The same kind of model as Group 2's, a DeepLabV3+, trained further on pictures from our own flights with the simulator's answers attached, by the benchmark package now on main (`G2_benchmark/README.md`). Group 2's DeepLabV3 never saw our route; this one did.
2. **What the number says.** 0.86 on the fast render and 0.85 on the path-traced render, over the same 1,100 captures as the two middle tiles, core components only (mirror, sunshield, bus). Scored by the same package, Group 2's recommended checkpoint reads 0.36 and 0.39 on these pictures.
3. **Why it is not the whole story.** It was scored on the route it trained on. The fairer number is the unseen-view subset, 537 captures at least 2 m or 10 degrees away from every training view: 0.88 fast, 0.87 path-traced. On its own held-out test split it reaches 0.91.
4. **Where it is still weak.** Mirror 0.97 and sunshield 0.92 are solid; bus 0.69, structure 0.54 and the foil blanket (MLI) 0.64 lag. Over all eight component classes the average is 0.75 fast and 0.74 path-traced.
5. **Where the numbers live.** The team-readable comparison table `/data/scratch/hzhang/jwst_output/G2_model_output/eval/comparison.csv`, dated 2026-10-24; the page keeps a copy of it in its own data folder, which the readings table under the tiles also reads.
6. **What it means for the plan.** It is our candidate eyes for Option B along the flight path, next to Group 2's checkpoint, and it is evidence that our pictures with the answers attached are exactly what eyes need to learn our views. That is the loop working: pictures out, better eyes back.

## Seeing the gap

*Headline:* Our flight views are new to Group 2's DeepLabV3 recogniser, and it shows: its core score on them is about half of its score on its own test images (0.35 against 0.84), and the spacecraft bus, the box on the sun-facing hot side, is missed entirely. Any model shown views it was never trained on drops like this. The number is the size of the gap we now have to close, not a verdict on the recogniser.

*What it means:* Group 2's DeepLabV3 learned from Group 2's own rendered pictures, not from the views our robot flies, so it reads our views at about half strength. Training on our own views fixes most of it: a DeepLabV3+ fine-tuned on our captures scores 0.86 on the same 1,100 views in both renders, 0.88 on the 537 views at least 2 m or 10 degrees away from anything it trained on, and recognises the bus at 0.7 where Group 2's checkpoint never does (`/data/scratch/hzhang/jwst_output/G2_model_output/eval/comparison.csv`; the `G2_benchmark/` package on main since 2026-10-25). That is the loop in section 03 working on the eyes before any brain reads them: our frames in, better eyes out.

*Terms:*
1. **Rasterized.** The group's name for the cheap render arm: Isaac's real-time RTX renderer, about 0.6 s a frame (the page also calls it the fast render; older records say "real-time"). Strictly it ray-traces with few rays and a denoiser rather than rasterizing, but the name is the one the whole group knows.
2. **Path-traced.** The slow arm, 128 samples per pixel, about 9.7 s a frame, used as the comparison point (`/data/groups/autonomous/runs/g3-i5_render_cost_af7e4fb/README.md`).
3. **The R2P question.** How much performance degrades when the same model, and later the same robot, moves from the fast render to the more realistic path-traced render, and what brings that degradation down. On these first readings the realistic arm scored slightly higher; the second chart says why.
4. **New to both.** Group 2's DeepLabV3 was trained on Group 2's own renders, so both of our arms are new to it.
5. **Core score.** The mean overlap between predicted and true masks (intersection over union, 0 to 1) for the three core components: mirror, sunshield, bus.
6. **A zero bar.** A real reading, not missing data: the recogniser never picked out that component in any of our 1,100 views.
7. **Fine-tuned on our views.** The same kind of model trained further on pictures from our own flights, with the simulator's answers attached, by the benchmark package now on main (`G2_benchmark/README.md`). "Unseen" views are at least 2 m or 10 degrees away from every view it trained on.
8. **Option A and Option B.** The two routes, as the sponsor and the weekly reports name them. Option A: the robot flies on a position estimated from the camera picture (vision-based navigation). Option B: the robot keeps flying on the simulator's exact position, nothing in the flight code changes, and Group 2's model scores what the camera saw, each score matched to where the robot was. The team does B first, then A.
9. **Delivery format A and B.** Two kinds of image package our capture tool writes for Group 2: format A is frames with camera pose labels, format B is frames with ground-truth masks (`interface/group2/GROUP2_DELIVERIES.md`). Format A's labels are what an Option A model trains on; format B's masks are what Option B scoring compares against.

*The PPO report saw the same thing:* The PPO package's report of 2026-10-20 trained small recognisers of its own, one per renderer, on its own pictures (65 training and 20 test views, two runs each). Trained and tested on path-traced pictures, core recognition rose from 16.5 % to 33.2 %, and on a fixed route swapping the input renderer changed 9 to 30 of 127 proposed actions. Different model, different pictures, same lesson: train on the pictures you fly with.

*Why the fast render scores lower:* Group 2's model was trained on fast renders, so the path-traced frames ought to be the stranger of the two, yet they score higher on every checkpoint. The reason is information, not looks: in our fast-render frames about a fifth of sunshield pixels are nearly black, and a black pixel gives the recogniser nothing to recognise; in path-traced frames almost none are. The difference is small, but it holds on all six checkpoints. Why those pixels are black is a question for Group 1, which Group 2 carry to them.

## The loop in one paragraph

**Where we are:** Stage 2. Stages 0 and 1 have working pieces to finish; Stage 2 is the decision that lets Stage 3 start.

1. **We fly and record.** The inspector flies its missions; we keep the trajectory and every camera frame, fast-render and path-traced, with the true masks.
2. **Group 2 trains a recogniser on our frames.** When the scene itself defeats recognition (lighting, materials), Group 2 take the finding to Group 1, who own the scene.
3. **The brain reads the picture.** Two ways: our own PPO, whose decisions already take image-derived inputs on the fork (card 1.2), and Group 2's model through the adapter, replacing the simulator's perfect answers (card 2.3). Neither is on main yet: this joint is missing today (Stage 2).
4. **We fly the same missions under both renderers.** The cheap rasterized render and the slow path-traced one, same seeds, same settings.
5. **The difference is the R2P result, and measuring it is ours.** Two gaps. Recognition along the flight path: Group 2's model on our views, fast render against path-traced, measured today (card 2.4). Behaviour: coverage, safety and abort rate per renderer for any brain that reads the picture, with the true-state flight as the reference, the R2P harness's job (card 3.1). Our PPO's replay is the first behaviour number: 9 to 30 of 127 proposed actions changed with the render.
6. **Failures go back to Group 2.** The frames where Group 2's model was wrong, by component, renderer and view; they retrain; we go round again.


## Which brain flies the missions

*In short:* Every mission needs a brain: three drivers, one car.

Every mission needs a brain: the policy that looks at what the robot knows and picks the next move. The renderers, Group 2's model and the R2P harness are about what the brain sees and how we measure it. The brain itself is a separate dial on steps 1, 4 and 5 of the loop. Three drivers, one car.

*Scripted:* hand-written rules: survey directionally, visit the eight components, keep the standoff, abort on a fault. The driver who follows a written route. Measured on 100 seeds by the gate (`autonomous/controllers/scripted_controller.py`); it is the floor every other brain is judged against. State: working; reproduced on the final head on 2026-10-20, the baseline of record.

*BC, behaviour cloning:* a student that watched the scripted brain fly and learned to copy it: collect demonstrations, train a network, check it flies as well as its teacher on seeds it never saw (`launchers/run_bc_workflow.py`). It exists to prove the learning pipeline end to end, and because a learned brain can later be fed what the rules cannot use, like Group 2's masks. State: v3.2 merged 2026-10-25; the team's own run completed 2026-10-27 and qualified, 48 of 48 validation flights within every limit (card 1.1); at the gate's scale it is safe on 100 of 100 flights and a near-exact copy of its teacher, whose slower mission, not the learning, keeps it short of the coverage bar; a student trained on the gate's own brain is in training.

*PPO:* a student that learned by trial and error: fly, get scored on coverage and safety, adjust, repeat (`autonomous/ppo/campaign.py`). Its purpose is to beat the floor, or to handle what rules cannot, like choosing where to look next. Its decisions already take image-derived inputs from its own recogniser, which makes it the first brain the renderer can affect; image-estimated position is its announced next step. State: first end-to-end report 2026-10-20; on the fork, not on main; code push announced, card 1.2.

*Why the brain matters for R2P, in short:* The renderer can only change what a brain that reads the picture does.

*Why the brain matters for R2P:* The R2P pilot flies the same missions twice, once under each renderer, and compares what the robot did. If the brain reads the simulator's true numbers, the picture never reaches it, so changing the renderer cannot change anything it does: the gap is zero by construction. Only a brain that takes something from the picture can be affected by the renderer. Our PPO already does, through its own recogniser; Group 2's masks or an estimated position would do the same for any brain through the adapter. That is why the step after Option B (card 2.1) comes before the pilot's closed loop: it decides which route we wire behind the socket, and how soon the pilot measures navigation with more than our own PPO.

---

## Stage 0 — Solid ground (built, qualified, documented)

*What we have.*
- A scripted inspector that flies three scenes (JWST, Roman, solar) and completes its missions and aborts: `autonomous/controllers/scripted_controller.py`, scenes in `interface/group1/group1_adapter.py` (`GROUP1_SCENE_FILES`).
- A qualification tool that re-flies the whole gate and every smoke before a merge: `launchers/run_qualify.py`, guide `qualify/README.md`. Latest full result on `main`: `/data/groups/autonomous/runs/qualify/8f0e083/` (`summary.md`, `latest.json`, one folder per smoke). The reference it compares against is now `8f0e083` itself: baseline of record since 2026-10-21 (`/data/groups/autonomous/decisions.md`, tag `baseline-2026-10-20`, pointer `qualify/baseline.json` merged to main on 2026-10-25). On 2026-10-19 and 20 that head reproduced the previous baseline (`/data/groups/autonomous/runs/qualify/3ad89ae/summary.md`) block by block: full gate GREEN with every smoke, the eight capability campaigns and all nine regional campaigns identical to their first measurements, the three trajectory datasets GREEN, the dense capture complete at 800 of 800 pairs; the BC pipeline ran every stage and its validation returned a verdict (no candidate passed, card 1.1).
- Operational constraints measured as campaigns (valves, delays, Clohessy-Wiltshire motion, propellant saver, coasting, close-up, all constraints with valves): code in `autonomous/environment/thruster_actuation.py` and `interface/run_config.py`; results in `/data/groups/autonomous/runs/qualify/8f0e083_campaign-<name>/`.
- Regional (per-component) inspection, eight families: `SEGMENT_NBV.md`, `autonomous/environment/segment_nbv_planner.py`; regional campaigns under `/data/groups/autonomous/runs/qualify/8f0e083_campaign-segment-<region>/` (all nine measured on 2026-10-19 and 10-20).
- Data for Group 2: image delivery formats A and B (frames with pose labels; frames with ground-truth masks) and the U2 trajectory package, `interface/group2/GROUP2_DELIVERIES.md` (section "Run it yourself from the shared clone"); ready-made trajectory datasets for all three scenes, `/data/groups/autonomous/runs/datasets/README.md`. Group 2 has already run the capture path from their own account: `/data/groups/benchmark/runs/option_b_updated_lighting_seeds_50_54_20261017/HANDOFF.txt` (five flights, 1,100 pairs of fast-render and path-traced frames with masks).
- The face of the project: the dashboard and the CLI, `code_explain/DASHBOARD_INTRO.md`, `HOW_TO_USE.md`, `interface/dashboard/README.md`. The CLI is flown by the capture smoke in every level-3 qualification (`/data/groups/autonomous/runs/qualify/8f0e083/smoke-capture/`).
- Guides for people and agents: `AGENTS.md`, `code_explain/WHERE_TO_LOOK_AI_read.md`, `code_explain/EXECUTION_FLOW_AI_read.md`. Rule since 2026-10-19: every merge request carries its guide updates.

*What is missing here:* nothing that blocks anyone. The project-manager seat keeps this ground solid (Stage 4 cards).

---

## Stage 1 — Basics we can finish alone (no Group 2 dependency)

*What we have:* BC v3.2 merged (floor claimed by its author, team run in progress); PPO training and recovery code with a kill/resume drill; a paired R2P harness that has flown and validated one pair; a dashboard and CLI that expose every scene, option and policy.
*What is missing:* a team-readable BC run that meets the floor; a PPO result merged and qualified on the shared runtime; the pilot-sized paired campaign; a browser check of the dashboard on each new head; a team decision on the constraints set.
*Give and receive:* one question for the sponsor (the valve profile, card 1.5), with Group 1's part of it carried by Group 2. Nothing else needed from Group 2.
*How we iterate:* each card ends with a published artifact (a checkpoint, a campaign folder, a decision line) and a qualification smoke that keeps it honest afterwards.

### Card 1.1 — Train the BC student until it matches the scripted floor · pickable today · next up
- *Have:* BC v3.2 on main since 2026-10-25 (!38): `launchers/run_bc_workflow.py`; stages `optimize, collect, train, dagger, validate` in `autonomous/behavior_cloning/workflow.py`; v3.2 adds scenario families and viewpoint goals for collection, region checks of 16,000 steps per check flight (`autonomous/behavior_cloning/p5_region_checks.py`), relabelling with range copies of every Hover row, publication on Total inspection with live 8-region recording, and the Dashboard's Stage 5 and 6 views (`code_explain/DASHBOARD_INTRO.md`); the per-stage episode counts live in `autonomous/behavior_cloning/flight_cases.py`. Its author's report of 2026-10-24 says 48 of 48 final-exam flights across the four skills, about as fast as the teacher; that evidence sits in a private folder, so the page does not cite it. Level 3 on the merged head: GREEN (`/data/groups/autonomous/runs/qualify/eb894c9/`). Earlier: on 2026-10-20 the pipeline on `8f0e083` ran through validation and no candidate passed (Phase 4 block 8). The team's own run of the merged pipeline, from the shared clone on main `409842c`, completed on 2026-10-27 and qualified (run folder `/data/scratch/jcirone/jwst_output/bc/learning/20261026_1100_bc_pipeline_6626/`, verdict in `/data/scratch/jcirone/jwst_output/bc/learning/20261026_1100_bc_pipeline_6626/validate/comparison.json`): after three DAgger rounds the student flew all 48 validation flights (16 nominal, 16 with hover and abort commands, 16 with viewpoint goals; 12,000 steps each) within every limit: zero safety violations, coverage 1.0 on every flight, 30 of 30 aborts and 30 of 30 returns completed, the same outcome counts as the scripted teacher. The student before DAgger failed 2 of the 48 on safety, so the DAgger rounds earned the pass. The run took 19 h 43 min of wall for 11 h 55 min of computing, through 14 preemption resumes. The gate-scale exam followed the same day (F.5): on the JWST scene's 100 gate seeds the student completed every flight with zero safety violations and every abort handled, standoff error 4.4 cm against the scripted brain's 5.1, but reached the 0.95 coverage bar on 55 of 80 nominal flights against the scripted brain's 80 of 80 (mean 0.953 against 0.995), because it copies the pipeline's slower optimised teacher (top speed 0.40 m/s against 0.56) and the pipeline's own exam gave it 12,000 steps; the simple scene is outside the checkpoint's contract. Controls of 2026-10-27 (ledger rows 27438–27445 and 27475–27478): the scripted brain flown under the student's exact mission reaches the bar on the same 55 of 80 flights, with coverage equal on 96 of 100; the student is a near-exact copy of its teacher, and the gap to the gate is the teacher's mission (slower speeds, a 38° planner cone), not the learning. At its own 12,000-step budget the student reaches the bar on 80 of 80, latest crossing 929 s against the scripted brain's 727 s. A BC flight restores its checkpoint's mission before take-off, so at the gate a student is counted on its planner's cone. The simple scene is retired: a pre-JWST placeholder, per the pipeline's author.
- *Missing:* a student trained on the gate's own brain: run started 2026-10-27 16:42 PDT from the shared clone at main 74a7c83 with a one-trial teacher search (the search's baseline is the gate's scripted settings; abort speed 0.7 m/s by the pipeline's rule), then the 100-seed exam at 8,000 steps. Milestone F was due 2026-10-19.
- *Iterate:* the exam of the gate-brain student → a BC playback smoke in the qualification tool so it is re-flown on every merge.
- *Who:* Jonathan

### Card 1.2 — PPO merged and qualified on the shared runtime · blocked by 2.5 (the merge request) · next up
- *Have on main:* `autonomous/ppo/campaign.py`, `autonomous/ppo/recovery.py`, `autonomous/ppo/training_config.py`, `autonomous/controllers/ppo_controller.py`, `launchers/run_ppo_training.py`; restart plumbing proven by `/data/groups/autonomous/runs/g3-07_ppo_killresume_a8402cb/README.md` ("restart plumbing, not policy quality").
- *Have on the fork, not in the team repo:* branch `ccoffrant/ppo-unet-source-wrapup-20261018` (236 files, all under `autonomous/src/ppo_unet_campaign/`, `autonomous/docs/ppo_unet_campaign/`, `autonomous/interface/ppo_unet_campaign/`). Start with `autonomous/src/ppo_unet_campaign/README.md` and `autonomous/docs/ppo_unet_campaign/ppo.md`. It touches nothing in the shared runtime; its `publication.md` says no merge was requested and that the author's key could not read the team repository. A first end-to-end report was shared with the team on 2026-10-20 (four pages plus a flight video): a completed PPO-guided mission of 63 captures over 548.5 m, return within 0.09 m, 112.5 simulated minutes, zero contacts; and a controlled recognition study with fresh U-Nets per renderer (65 training and 20 test views, two runs) in which training on path-traced images raised core recognition on path-traced tests from 16.5 % to 33.2 %, and swapping the input renderer changed 9 to 30 of 127 proposed actions. A code push to GitLab is announced for the week of 2026-10-20.
- *Video:* media/ppo_63_captures_4x.mp4 | The report's mission replay at four times its speed (22 s, silent): the route with its 63 capture positions, the camera image and the prediction of the package's own recogniser, and the mission numbers. The replay itself states that recognition scores are reported separately and no navigation benefit is shown.
- *Missing:* G.3 long-partition sbatch with checkpointing (#40), G.4 multi-seed sweep (#41), G.5 curves (#42), G.6 evaluate against the learned-policy floor (#43). And two decisions: whether the fork package merges as a self-contained research package (level 1, with guides), and what, if anything, plugs into the dashboard's PPO option.
- *Iterate:* the merge request for the fork package (card 2.5; access to the team repository was granted on 2026-10-26) → qualify → the dashboard plays the published checkpoint.
- *Who:*

### Card 1.3 — From one paired attempt to the pilot matrix · pickable today
- *Have:* **harness v1.3 on main since 2026-10-27 (!40, with two review follow-ups merged the same morning as !41)**: two arms per allocation with separate Kit cache slots, the Kit-viewport launch as the default, every flight knob sealed into the plan, ten checks instead of nine, ECC memory windows judged by the job's accounting state, the Kit cache root guarded like every other writer; it still plans the scripted policy only. Qualified from two accounts: the author's level 1, and a second member's level 3 (3,481 tests, CLI, seed-50 flights byte-identical, drift flights, smokes, capture smoke) plus that member's own one- and two-worker paired flights (1 pair, 2,400 steps per arm) passing all ten checks. Guides: `autonomous/src/r2p_harness/README.md` (plain tour `autonomous/src/r2p_harness/FOR_HUMANS.md`). Earlier evidence stands: one validated v1.2 pair published (`/data/groups/autonomous/runs/g3-08_pair_r2p_20261014T003327Z_428d4455/README.md`, nine checks); render cost measured (`/data/groups/autonomous/runs/g3-i5_render_cost_af7e4fb/README.md`, about 9.7 s per path-traced frame against 0.6 s); the resumable campaign runner (`launchers/run_r2p_campaign.py`, `autonomous/evaluation/r2p_campaign.py`); the proposed matrix (`autonomous/evaluation/sweeps/r2p_pilot_v1.json`).
- *Missing:* unchanged: the `closed_loop` mode is refused until a policy consumes images; H.2 render settings agreed with Group 2; board hygiene on H.1 and H.7.
- *One measurement to plan with:* the two-worker mode is correct, but on the shared card two concurrent arms took 632 s each where one worker flew them one after the other in 231 s and 211 s, so one worker per pair is the default until a ladder measurement says otherwise. The v1.3 flight evidence sits in a member's scratch until published.
- *Iterate:* unchanged: dry-run the campaign runner on the proposed matrix with the scripted policy → publish the folder → Group 2's paired image set at scale and the dress rehearsal for Stage 3.
- *Who:*

### Card 1.4 — The dashboard and CLI as the face of the project · pickable today
- *Have:* every scene, delivery option, regional mode and policy family is in the dashboard (`interface/dashboard/dashboard_static/index.html`, policies under `interface/dashboard/dashboard_policy/`); the CLI (`interface/cli_runtime.py`) is flown on every level-3 run; unit tests `tests/interface/dashboard/`. A streamed session now finishes its deliverables before closing (merged 2026-10-19, `code_explain/DASHBOARD_INTRO.md`, "Close session").
- *Missing:* a thorough front-to-back test of the dashboard on the new code. The merges since 2026-10-15 touched both the browser front end and the server back end, and we still need to verify on the current head that the front end connects correctly to the back end: start a session, stream it, close it, play a policy back. The CLI path is exercised by the capture smoke in every level-3 qualification; the browser path is not. BC and PPO playback from the dashboard also need published checkpoints (cards 1.1, 1.2). GitLab Pages cannot host the dashboard (it is a server bound to localhost that submits Slurm jobs); it stays per-user on the workstation via `HOW_TO_USE.md` section 1.
- *Iterate:* a written browser checklist run on each head before merge → later a scripted browser smoke in the qualification tool.
- *Who:*

### Card 1.5 — Close the constraints set (activity D) · pickable today (a team decision)
- *Have:* every constraint measured at the gate's scale: `/data/groups/autonomous/runs/qualify/8f0e083_campaign-{valves,delays,cw,propellant-saver,coasting,close-up,all-constraints-with-valves}/`.
- *Missing:* D.4 fuel and delta-v accounting as the record (#24); D.6 the all-constraints gate green (#26); the stress evidence. Three findings need a team answer: the published valve profile is too slow for the episode budget (question for the sponsor, and for Group 1 through Group 2), the coasting band trips the corridor rule, the close-up does not return to inspection.
- *Iterate:* decide the recorded set → re-run `--campaign all-constraints-with-valves` → one line in `/data/groups/autonomous/decisions.md`.
- *Who:*

---

## Stage 2 — The hinge: a brain that reads the picture, on main

*What we have:* an empty observation socket in our launcher; Group 2's segmentation model; our PPO, whose decisions already read the picture through its own recogniser, on the fork outside the shared code. Three pieces, and an agreed order since 2026-10-26: Option B first (nothing in the flight code changes), then Option A; our PPO merge runs alongside.
*What is missing:* the merge of our PPO (card 2.5, then 1.2), which needs no vote; the live wrapper on our own loader (card 2.2); the decision on the step after Option B (card 2.1, question 3 in section 02) and the wiring behind the socket that follows it (card 2.3).
*Give and receive:* we need from Group 2 the predicted masks per capture (their scores are in hand; the loader is ours now); we give Group 2 paired images at scale and the frames where Group 2's model fails. Group 1 holds the lighting change that would light the three components that are dark in the training frames today; Group 2 work with Group 1 on it, we do not ask Group 1 directly.
*How we iterate:* decide → merge or wire → fly the same seeds under both renderers → the behaviour gap is the first closed-loop R2P number → failures back to Group 2 → retrain → repeat.

### Card 2.1 — Decide what the robot sees · decided in part 2026-10-26: Option B first, then Option A · open: the step after Option B, pickable today, a team decision with Group 2 in the room · blocks the closed-loop Stage 3 cards (3.1, 3.3)
- *Have:* the robot reads perfect simulator state: `launchers/run_autonomous.py` line 41, `OBSERVATION_SOURCES = ("truth",)`. The observation socket for a Group 2 model is refused on purpose: `sbatch/run_webrtc.sh` lines 108–111 ("Group 2 has not published a compatible target-relative state model"). What the socket was written to accept is a full state (position, quaternion, velocities): `interface/group2/group2_adapter.py` (`STATE_COMPONENT_SIZES`). The R2P harness says the same: `autonomous/src/r2p_harness/README.md` section 1, closed loop refused until a policy consumes images.
- *What Group 2's package provides:* a model that labels every pixel as one of nine classes (background plus our eight component families): `/data/groups/benchmark/records/g2_v2_deeplab_package_20261015/model_card.md` and `release.json` (Tier 2, recommended seed 1, 44–48 ms per 1920×1080 frame on one GPU shard; trained on fast renders only; its model card lists solar array, antenna and sensor as not yet supported because they are unlit in its training frames, and asks that it not be run on Roman). Tier 1 from-scratch model: `/data/groups/benchmark/records/g2_v2_unet_recipe_17717/`. Group 2's own view-angle diagnostics: `/data/groups/benchmark/records/g2_v2_coverage_report_14891/g2_v2_coverage_report.html`.
- *What the fork branch built:* its own ten-class segmentation model feeding predicted masks into a PPO policy's input, outside the shared runtime: fork branch `ccoffrant/ppo-unet-source-wrapup-20261018`, files `autonomous/interface/ppo_unet_campaign/perception-contract.json` and `autonomous/docs/ppo_unet_campaign/perception.md`. Its decisions take image-derived inputs (an image-feature state and the recogniser's predicted foreground), motion runs on the simulator's true state; its replay changed 9 to 30 of 127 proposed actions when the input render was swapped (`autonomous/docs/ppo_unet_campaign/README.md`). It touches nothing in the shared runtime.
- *Missing:* the open part of the decision, questions 1 and 3 in section 02: who builds the position model when we turn to Option A, and what the next closed-loop step after Option B is (masks in the loop, question 2, is one answer to it). The resolutions, in code terms, in the agreed order:
  1. **Option B: measure along the flight path, first (agreed 2026-10-26).** Change nothing in the flight code. Group 2's scores on our 1,100 saved pictures (card 2.4) come with per-capture counts keyed by our capture ids (`/data/groups/benchmark/records/g2_flight_captures_optionB_aspect_23062/flight_eval_aspect/per_capture_stats.npz`); our pairs tables give the control step and simulation time of every capture id (`/data/groups/benchmark/runs/option_b_updated_lighting_seeds_50_54_20261017/group2/optionB/auto_capture/<run>/episode_<key>/pairs.csv`), and each flight's telemetry gives position and attitude per step (`/data/groups/benchmark/runs/option_b_updated_lighting_seeds_50_54_20261017/scripted/cli/webrtc/<run>/metrics/telemetry.csv`). So the scores can be placed along the flight path and summed from take-off onward today, with nothing more from Group 2 (card 3.0); the predicted masks per capture are the one thing still to ask for. R2P stays a statement about recognition, never about navigation.
  2. **Our PPO on the picture, alongside.** Merge the fork package as a research package (card 2.5, level 1), then bring its policy into the shared runtime, as a controller or behind the observation socket (card 1.2), and fly it under both renderers with the R2P harness (card 3.1). The brain already reads the picture; the work is integration, and all of it is ours. Its replay is a behaviour number we can quote today.
  3. **Masks in the loop, the candidate step after Option B.** Keep the simulator's true position. Add an estimator that takes the predicted mask and the true pose and works out which surfaces were seen, and let the regional planner plan on that instead of its ray cast. Coverage is geometric today, so this is a new module of a few days, plus wiring Group 2's model into the capture step and a smoke test. The cheapest closed loop, because every input exists; it needs the live wrapper on our own loader (card 2.2); Group 2's first adapter gives the interface to build against.
  4. **Option A: position from the camera (image to pose), after Option B.** Add a value to `--observation-source` that calls a position-and-pointing model and fills the six velocities either from the simulator (a small adapter change) or from consecutive estimates, then switch on the R2P harness's `closed_loop` mode. The position model is weeks of work and does not exist yet. Two candidate builders: Group 2, trained on our delivery-format-A frames, which carry position and attitude labels (`interface/group2/GROUP2_DELIVERIES.md`), or the PPO track, which announced it on 2026-10-20 as its next iteration (card 1.2). The only version where the renderer can change where the robot flies.
  5. **Anomaly close-up, parked.** Needs a damage signal the scene does not have and an anomaly detector that no plan includes yet. Parked.
- *Iterate:* the agreed order goes into `/data/groups/autonomous/decisions.md` and the U1 contract (#70), not yet written → the along-the-path figure (card 3.0) and the PPO merge (cards 2.5, 1.2) run now → the step after Option B, once decided, starts the wiring (card 2.3).
- *Who:*

### Card 2.2 — Our loader for Group 2's models, and the live wrapper · pickable today · next up
- *Have:* the loader, on main since 2026-10-25: `G2_benchmark/models/checkpoints.py` loads Group 2's six original checkpoints by kind and seed, with their network definitions and scorer vendored and listed in `G2_benchmark/VENDORED.md`, and the package can score any of them on our views (`G2_benchmark/eval/score.py`). Group 2's own package, its weights and manifests, all readable (`/data/groups/benchmark/records/g2_v2_deeplab_package_20261015/`). The interface the live path needs is spelled out by Group 2's first adapter, readable at `/data/groups/benchmark/runs/csiu-pr144-component-recognition-jpskrzsn/source/benchmark/src/perception/observation_adapter.py`: one RGB frame in; a status, per-component hypotheses and a mask out; never the simulator's truth. Think of a vending machine: we now hold the key to every can inside (the loader); what is missing is the slot on the front that takes one coin and hands back one can (the wrapper).
- *Missing:* the live wrapper, ours to build: that interface on top of our loader, a five-line load-and-predict check on one of Group 2's own delivery-format-B frames (`/data/groups/benchmark/runs/option_b_updated_lighting_seeds_50_54_20261017/group2/optionB/auto_capture/<run>/episode_<key>/step_<n>/rgb_rt.png` against `semantic_segmentation.png`), and a qualification smoke. Nothing is needed from Group 2 for this card any more.
- *Iterate:* wrapper → check → smoke → card 2.3 wires it behind the observation socket.
- *Who:*
### Card 2.3 — Wire the chosen model behind the observation socket · blocked by 2.1 and 2.2
- *Have:* the adapter and reader scaffolding, `interface/group2/group2_adapter.py`, `interface/group2/group2_reader.py`; the capture path that already writes fast-render and path-traced frames with ground-truth masks at a cadence (`interface/group2/capture_delivery.py`); the R2P harness's truth-firewall check that will catch a leak of oracle state (`autonomous/src/r2p_harness/README.md` section 8).
- *Missing:* a new observation source value, the call to Group 2's model at capture cadence, the predicted mask stored beside the ground-truth mask in the capture archive, a qualification smoke that flies it, and guide updates.
- *Iterate:* a stub first (ground-truth masks with noise, no model) so the plumbing is tested → Group 2's frozen checkpoint → the R2P harness's `closed_loop` mode can be switched on.
- *Who:*

### Card 2.4 — Score Group 2's model on our flight views, rasterized against path-traced · done 2026-10-19 by Group 2 · the first open-loop R2P evidence
- *Have:* Group 2 flew five delivery-format-B flights with our CLI (`/data/groups/benchmark/runs/option_b_updated_lighting_seeds_50_54_20261017/`, 1,100 pairs of fast-render and path-traced frames with masks) and scored all six frozen checkpoints on them the same morning: `/data/groups/benchmark/records/g2_flight_captures_optionB_22900/flight_eval/report.md` (frames resized to 1920×1080) and `/data/groups/benchmark/records/g2_flight_captures_optionB_aspect_23062/flight_eval_aspect/report.md` (1920×1600, closer to our 2464×2056 aspect). Per-capture statistics in `per_capture_stats.npz` beside each report.
- *What the numbers say (both resizes agree):* on our flight views the recommended Tier 2 checkpoint scores core mIoU 0.35–0.36 on the fast render and 0.38–0.39 on path-traced, against 0.84 on Group 2's own test split. Mirror and sunshield hold at 0.45–0.65; bus collapses to about 0.00; the smaller Tier 1 model does slightly better than Tier 2 here. Path-traced frames score 0.03–0.04 higher than fast-render frames on every checkpoint, and the report's dark-pixel table points at why: in our fast-render frames 19 % of sunshield pixels are nearly black against under 1 % in path-traced.
- *What it means:* Group 2's model does not transfer from its own rendered dataset to our flight views yet, and the renderer gap on our views is real, small and in path tracing's favour. That is exactly the feedback the loop is for: our views and lighting are what Group 2 should train on next (card 3.2), and the lighting in our fast-render frames is a question for Group 1 (card 2.6). The fine-tuned result in section 05 shows the fix works: trained on our views, the same kind of model reaches 0.86 on these pairs.
- *Missing:* nothing on this card. Our own 800-pair dense reference can be added when the pool allows.
- *Who:*

### Card 2.5 — Bring the fork's PPO + U-Net package into the team repository · pickable today: access granted 2026-10-26, merge request next · our route to a picture-reading brain on main · next up
- *Have:* the branch on the fork (card 1.2), with its own CPU-only checks (`python autonomous/src/ppo_unet_campaign/perception/verify_sources.py`). Its recogniser is its own; for Group 2's models the team now has `G2_benchmark/` on main (card 2.2).
- *Missing:* the merge request (access to the team repository for the branch's author was granted on 2026-10-26; the branch is not on the team repository yet); the guide updates the standing rule requires; a decision whether anything in it should run from the shared runtime.
- *Iterate:* request → level-1 qualification (no shared files touched) → merge → the roadmap links to it as the record of the demo.
- *Who:*

### Card 2.6 — What we need from Group 1, through Group 2
- The sun-vector and lighting change for the training frames, in which solar array, antenna and sensor are unlit in nearly every frame (Group 2's model card, "Known limitations", notes that Group 1 is looking into it). Every Group 1 ask of ours goes through Group 2: they own the perception side and already work with Group 1 on the assets, so one channel carries every scene and lighting request.
- The render-settings convention for paired runs, H.2 (#45).
- An answer on the valve profile against the episode budget (card 1.5).
- *Who:*

---

## Stage 3 — The loop itself (needs Stage 2)

*What we have:* every instrument: the R2P harness, the campaign runner, the qualification tool, the deliveries, the datasets, three scenes.
*What is missing:* first the Option B figure: Group 2's recognition scores placed along our flight path under both renderers (card 3.0, ours, nothing more needed from Group 2); then a picture-reading policy inside the shared runtime (our PPO after cards 2.5 and 1.2, or any brain behind the socket after card 2.3), so that the renderer can change behaviour; the pilot run; the feedback path to Group 2 as a routine.
*Give and receive:* we give Group 2 failure frames by component, renderer and view angle; we receive retrained checkpoints; Group 2 carry to Group 1 the scene findings (lighting, materials) that the failures expose.
*How we iterate:* the along-the-path figure → failures back to Group 2 → pilot → rank what matters → retrain → re-fly → freeze for the full evaluation.

### Card 3.0 — Option B: the recognition gap along the flight path · pickable today · ours, nothing more needed from Group 2 · next up
- *Have:* Group 2's scoring of our 1,100 saved pictures with per-capture counts keyed by our capture ids (`/data/groups/benchmark/records/g2_flight_captures_optionB_aspect_23062/flight_eval_aspect/per_capture_stats.npz`: twelve arrays, 1,100 captures by ten classes, true positives, false positives and false negatives per capture, checked 2026-10-25); our pairs tables with the control step and simulation time of every capture id (`/data/groups/benchmark/runs/option_b_updated_lighting_seeds_50_54_20261017/group2/optionB/auto_capture/<run>/episode_<key>/pairs.csv`, all 1,100 ids match); each flight's telemetry with position and attitude per step (`/data/groups/benchmark/runs/option_b_updated_lighting_seeds_50_54_20261017/scripted/cli/webrtc/<run>/metrics/telemetry.csv`); our own fine-tuned DeepLabV3+ scored on the same pairs (section 01, fourth tile; `/data/scratch/hzhang/jwst_output/G2_model_output/eval/comparison.csv`).
- *Missing:* the figure itself: for each flight, the core score per capture in flight order under both renderers, the gap per capture, and the running sum from take-off; one small script in the team repository that reads the three files and writes the figure and a table beside it to `/data/groups/autonomous/runs/`; the same figure for the fine-tuned copy. Group 2's predicted masks per capture (section 06, question 1) are not needed for this; they are for looking at the failures afterwards (card 3.2).
- *Iterate:* script → figure published → the first open-loop R2P result on the page (section 05) → the failures by component, renderer and view go back to Group 2 (card 3.2) → when we are satisfied with Option B's performance, the step after it (card 2.1).
- *Who:*

### Card 3.1 — The R2P pilot (activity I) · closed loop needs 1.2 or 2.3; the scripted perception-replay part can start after 1.3
- *Have:* the proposed matrix (`autonomous/evaluation/sweeps/r2p_pilot_v1.json`), the campaign runner, 100-seed scripted evidence from the gate.
- *Missing:* I.1 policies (#51; scripted now, PPO when 1.2 merges, BC when 1.1 publishes), I.2 matrix agreed (#52), I.3 run (#53), I.4 bootstrap confidence-interval method signed off (#54, waiting since 2026-10-15), I.6 rank dimensions for the full evaluation (#56); the sponsor's evaluation criteria, requested and not answered.
- *Who:*

### Card 3.2 — Failures back to Group 2, and through them to Group 1, as a routine · pickable today (2.4 delivered the scores) · next up
- *Have:* capture archives that hold fast-render and path-traced frames and ground-truth masks per step; Group 2's own view-angle diagnostics (`g2_v2_coverage_report_14891`) showing where recognition drops in rear-low views.
- *Missing:* a small script that, from a flight archive plus predicted masks, lists the frames where the prediction and the ground truth disagree by component, renderer and view bin, and writes them to a folder Group 2 can read. Then a cadence (weekly) for sending it.
- *Who:*

### Card 3.3 — Learned policies on perception (PPO estimated-state track, G3-19 adaptive inspection) · blocked by 1.2 or 2.3
- *Have:* PPO and BC on main that read oracle state; on the fork, our PPO whose decisions already take image-derived inputs from its own recogniser (card 1.2).
- *Missing:* the same policies fed the perception-based observation, trained and evaluated under both renderers.
- *Who:*

### Card 3.4 — Faults, aborts and degraded operation (G3-20) · partly blocked by Group 2's temporal-fault fixtures (U2 #71)
- *Have:* abort behaviour measured in every campaign (every abort completes; `/data/groups/autonomous/runs/qualify/8f0e083/summary.md`), the CLI's `abort_return` scenario (`interface/cli_runtime.py`).
- *Missing:* fault injection and reacquisition; the temporal-fault fixture from Group 2 (#71, sign-off pending).
- *Who:*

---

## Stage 4 — Closing: freezes, evaluation, report, release

### Card 4.1 — Baseline of record and the freezes
- *Have:* Phase 4 verification of `8f0e083` in eight self-chaining blocks, all done by 2026-10-20 (full gate GREEN; eight capability campaigns and nine regional campaigns identical to their first measurements; three datasets GREEN; dense capture 800 of 800 pairs; the BC pipeline through validation, no candidate passed); the decisions line of 2026-10-21 naming `8f0e083` the baseline of record (`/data/groups/autonomous/decisions.md`); tag `baseline-2026-10-20`; the pointer `qualify/baseline.json` merged to main on 2026-10-25 after level 3 GREEN (`/data/groups/autonomous/runs/qualify/06c5666/`).
- *Missing:* the scene and dataset freeze and the checkpoint freeze (plan milestones, dates to be re-set by the team); nightly qualification (five decisions pending); the Roman adapter protocol.
- *Who:*

### Card 4.2 — Full R2P evaluation (activity J) · blocked by 3.1 and the freezes
- J.1 (#57), J.3 (#59), J.4 (#60), J.5 (#61), J.6 every cell traces to an artifact (#62). Milestone due 2026-11-23.
- *Who:*

### Card 4.3 — Report, release and evidence-linked assessment (activity K, G3-23, G3-24)
- K.2 (#64), K.3 every claim cites its source cell (#65), K.4 publish to `/data/shared/checkpoints/` (#66), K.5 reproducibility drill (#67), K.6 lessons and decision log (#68). The qualification folders and campaign folders under `/data/groups/autonomous/runs/` are the traceability this needs.
- *Who:*

### Card 4.4 — Stretch decisions (G3-10S vision policy, G3-11S mid-tier baseline, G3-14S Pareto)
- Note: a vision policy (G3-10S) is by definition "a policy that consumes images", the thing Stage 2 needs. If the team chooses masks for the socket, G3-10S and card 3.3 become the same work.
- *Who:*

---

## Give and receive, on one table

| Direction | What | Where it lives today | State |
| --- | --- | --- | --- |
| Group 3 → Group 2 | Trajectory datasets, three scenes | `/data/groups/autonomous/runs/datasets/README.md` | delivered |
| Group 3 → Group 2 | Image delivery formats A and B (pose labels; masks), self-service | `interface/group2/GROUP2_DELIVERIES.md`; their run `/data/groups/benchmark/runs/option_b_updated_lighting_seeds_50_54_20261017/` | working from their account |
| Group 3 → Group 2 | Paired fast-render and path-traced images at pilot scale | card 1.3 | one pair published |
| Group 3 → Group 2 | Failure frames by component, renderer, view | card 3.2 | not built |
| Group 2 → Group 3 | Segmentation model package | `/data/groups/benchmark/records/g2_v2_deeplab_package_20261015/` | delivered 2026-10-16 |
| Group 2 → Group 3 | Loader for their checkpoints | no longer needed: `G2_benchmark/models/checkpoints.py` on main loads all six (2026-10-25) | resolved on our side |
| Group 2 → Group 3 | Fast-render-versus-path-traced scores on our flight views, with per-capture counts | `/data/groups/benchmark/records/g2_flight_captures_optionB_aspect_23062/flight_eval_aspect/report.md` (and the 1920×1080 scoring beside it, `/data/groups/benchmark/records/g2_flight_captures_optionB_22900/flight_eval/`) | delivered 2026-10-19 |
| Group 2 → Group 3 | Predicted masks per capture, keyed by our capture ids | not in the scoring records (they hold `per_capture_stats.npz`, `report.md`, `summary.json` only) | to ask |
| Group 2 → Group 3 | Position-and-attitude model from live camera frames (question 1) | none exists; the observation socket is still refused (`sbatch/run_webrtc.sh` lines 108–111) | not started |
| Group 2 → Group 3 | Temporal-fault fixture (U2) | #71 | sign-off pending |
| Group 1 → Group 2, 3 | Lighting change for the hot-side components | Group 2 model card, "Known limitations" | investigating |
| Group 1 → Group 3, through Group 2 | Render-settings convention (H.2) | #45 | open |
| Group 3 → sponsor, and Group 1 through Group 2 | Valve-profile question | card 1.5 | not yet asked |

## Questions to ask, word for word

Copy one and paste it where the conversation happens; the wording carries the evidence.

*Group 2:*
1. Can you return the predicted masks for the 1,100 pairs you scored, both renders, keyed by our capture ids, next to the per-capture counts already in `/data/groups/benchmark/records/g2_flight_captures_optionB_aspect_23062/flight_eval_aspect/per_capture_stats.npz`?
2. Your release recommends DeepLabV3 tier 2 seed 1, while your own scoring on our views puts your three U-Nets about 0.04 higher on the core components (`/data/groups/benchmark/records/g2_flight_captures_optionB_aspect_23062/flight_eval_aspect/report.md`, "Paired Tier 2 minus Tier 1"). Which checkpoint should the loop use, and why? For scale, the team's DeepLabV3+ fine-tuned on our views reaches 0.86 on the same views (section 05).
3. When the team turns to Option A after Option B, would Group 2 train the position-and-attitude model on our delivery-format-A frames, which carry position and attitude labels (`interface/group2/GROUP2_DELIVERIES.md`)? Our PPO track has announced the same model as its next step, so a yes means two builders to coordinate and a no means one.
4. Will Group 2 build anomaly detection this term? A yes or no decides whether the anomaly close-up (card 2.1) stays parked.

*The sponsor:*
5. We deliver Option B first: the recognition gap along the flight path, with Group 2's model and our own fine-tuned model on our views, plus the behaviour gap with our own PPO flying on the picture under both renderers once it is on main. Option A, the robot flying on a position estimated from the camera, comes after, because no such model exists yet on either side and the shared workstation cannot give it the GPU hours in the time left. Is that the scope you expect?

## Board hygiene
- Milestones D, E, H (due 2026-10-12) and F (due 2026-10-19) have passed; re-date them to what the team means.
- Add cards for Stage 2 (2.1–2.6); none exist on the board today.
