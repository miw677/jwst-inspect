# Cosmos 3 Access For Group 2 And Group 3

Cosmos 3 is NVIDIA's video world model, and this project runs it for you on a dedicated edge box so it costs none of the shared workstation GPU. A short clip takes about ninety seconds. You reach it from the workstation over a local address with a key your two teams share.

Read section 5 before planning any work around this. Cosmos 3 is very good at some things and flatly wrong at others, and knowing which is which will save a team several weeks.

## Contents

- [1. Getting Access](#1-getting-access)
- [2. Your First Request](#2-your-first-request)
- [3. Generating A Still](#3-generating-a-still)
- [4. Generating A Clip](#4-generating-a-clip)
- [5. What Cosmos 3 Is Actually Good At](#5-what-cosmos-3-is-actually-good-at)
- [6. Group 2 Notes](#6-group-2-notes)
- [7. Group 3 Notes](#7-group-3-notes)
- [8. The Other Lane](#8-the-other-lane)
- [9. Sharing It](#9-sharing-it)
- [10. Recording Your Results](#10-recording-your-results)
- [11. Troubleshooting](#11-troubleshooting)
- [12. Reference Numbers](#12-reference-numbers)
- [13. Requests](#13-requests)

## 1. Getting Access

Three things are true and each one saves you a wasted hour.

**Your code runs on the workstation.** The address below is local to it, so a JupyterHub notebook, a Slurm job, or an SSH session all work. Your laptop cannot reach it. This is verified from inside both an ordinary batch job and an Isaac Sim container, so it works wherever you already work.

**You do not need a GPU allocation.** Generation happens on the other box. Never request GPU slices just to call this; that holds a student GPU idle while something else does the work.

**Your key is on the workstation, readable by your team.**

```bash
source /etc/jwst/cosmos-member.env      # sets JWST_COSMOS_MEMBER_KEY
echo ${JWST_COSMOS_MEMBER_KEY:+key loaded}
```

Group 2 and Group 3 members can read that file. It opens the Cosmos lane and nothing else on the network, so it is safe to use in your scripts, but keep it out of git and out of any notebook you commit. In Python:

```python
import os
KEY = os.environ["JWST_COSMOS_MEMBER_KEY"]
BASE = "http://127.0.0.1:8715"
HEADERS = {"Authorization": f"Bearer {KEY}"}
```

If `source` fails with a permission error, you are not in the group yet. See section 13.

## 2. Your First Request

Start here, because it separates "the service is down" from "my code is wrong" in one call.

```python
import requests
print(requests.get(f"{BASE}/proxy_health", timeout=10).json())
print(requests.get(f"{BASE}/v1/models", headers=HEADERS, timeout=20).json())
```

The first call needs no key and tells you the service is alive. The second lists what is being served and should show `nvidia/Cosmos3-Edge`. Use that exact string as the model id in every request.

## 3. Generating A Still

One thing here costs people a day if nobody warns them, so it is worth stating plainly.

**You must send the generation settings yourself.** The service applies no defaults. If you leave out the size, step count, guidance scale or flow shift, you will get output that looks plausible and is not what this model is meant to produce, with no warning and no error. The values below are the correct ones for the checkpoint being served, and they are not the same as the values published for the larger Cosmos models.

```python
import base64, requests

body = {"model": "nvidia/Cosmos3-Edge",
        "prompt": "A robot arm inspecting a metal panel, photorealistic.",
        "size": "640x640", "n": 1, "seed": 50,
        "num_inference_steps": 50, "guidance_scale": 5.0, "flow_shift": 3.0}

r = requests.post(f"{BASE}/v1/images/generations", json=body, headers=HEADERS, timeout=600)
r.raise_for_status()
open("still.png", "wb").write(base64.b64decode(r.json()["data"][0]["b64_json"]))
```

That takes about two seconds. Keep `seed` fixed when you want a run to be reproducible and vary it when you want variety.

## 4. Generating A Clip

This is the mode that matters for augmenting a rendered dataset: give the model a frame your own pipeline produced and let it generate motion from it.

Two API details to get right. The video route takes form fields rather than JSON. And your frame goes in the field named `input_reference`; there is a similar-looking field called `image_reference` that expects something else and will reject a plain file with a confusing message about invalid JSON.

```python
import requests

form = {"model": "nvidia/Cosmos3-Edge",
        "prompt": "The camera drifts slowly around the structure.",
        "short_edge": "480", "num_frames": "49", "fps": "24",
        "num_inference_steps": "20", "guidance_scale": "5.0", "flow_shift": "3.0",
        "seed": "50"}
files = {"input_reference": ("frame.png", open("frame.png", "rb").read(), "image/png")}

r = requests.post(f"{BASE}/v1/videos/sync", data=form, files=files,
                  headers=HEADERS, timeout=1500)
r.raise_for_status()
open("clip.mp4", "wb").write(r.content)
```

Drop `files` entirely to generate from the prompt alone. Frame counts of 25, 49 and 121 are known to work; test any other length before building a batch on it. Keep your timeout generous, in the several-minute range, because a long clip legitimately takes minutes and a timeout that is too tight looks like a failure.

Your input frame must be under 64 MB, which is far above any sensible render.

## 5. What Cosmos 3 Is Actually Good At

Cosmos 3 is a Physical AI world model. It learned from embodied and driving scenes: robots, vehicles, rooms, roads, manipulation. That is where it is strong, and it was verified producing correct, well-composed results on exactly those subjects.

**It does not draw spacecraft from a text description.** Prompts asking in prose for a segmented gold telescope mirror against black space came back sharp, coherent, and unrelated to what was asked. This was measured on the running service, with the correct settings, on four different project space prompts. The model is not broken and it is not misconfigured; the subject is simply outside what it learned.

What follows from that:

- **Do not plan a deliverable around text-to-image or text-to-video of JWST.** For a rendered picture of the telescope, Group 1's OpenUSD scene under path tracing is the tool that does that job properly.
- **Image-to-video from your own rendered frame is the promising mode, and the one to test first.** Given a real frame the model has something concrete to continue, and a conditioned run on a photographic input produced a correct, coherent clip. Whether that still holds when the input is a rendered JWST view is genuinely unknown, because nobody has tried it. That is a one-hour experiment, not a three-week assumption.
- **A negative result here is worth publishing.** If Cosmos-generated augmentation does not improve your metric, that is a finding for the data card, reported with its confidence interval.

## 6. Group 2 Notes

Your interest is the augmentation study: does Cosmos-generated video data improve a perception metric. Ninety seconds per clip instead of twenty-one minutes is what makes a real sample size possible, so the study is now worth designing properly.

Suggested order, with a deliberately small first step.

1. **Run the conditioning check before you design anything.** Take a handful of frames your Replicator pipeline already produced, send each through the clip route as `input_reference`, and look at the results. This tests the assumption the entire study rests on.
2. **Let that evidence decide the study.** If the clips are coherent, scale up and design your splits around them. If they are not, write it up as the finding, with the frames and clips as evidence, and spend the weeks on something that moves your baseline.
3. **Keep generated data out of your test split.** Augmentation belongs in training only. A test set containing synthetic augmentation cannot tell you whether augmentation helped.
4. **Record the settings for every clip**, per section 10, including the model id exactly as served. Do not compare clips from this lane against clips from the other lane in section 8; they are different checkpoints.

## 7. Group 3 Notes

You have two interests here and only one of them is generation.

**Your edge benchmark shares a box with this service.** The edge node you measure policy inference on is the same box that serves Cosmos, and the Cosmos engine takes that GPU whenever a request arrives. **Latency measured there while Cosmos is serving is not a clean number.** Before any edge benchmark run you intend to report, request a quiet window per section 13 and note in your sidecar that the box was quiet. A contended latency number understates your policy and nothing in the result will reveal the error.

**Generation is secondary for you.** For clips for the research video or to illustrate a failure mode, sections 3 and 4 apply unchanged. Nothing in your R2P evaluation depends on Cosmos and it should stay that way: your headline result is a rasterized-to-path-traced gap measured in Isaac Sim, and a world model has no place in that measurement chain.

## 8. The Other Lane

There is a second, older way to generate: `jwst-cosmos`, which runs a different Cosmos checkpoint locally on a Slurm allocation of the shared GPU.

```bash
jwst-cosmos test                          # checks the lane, uses no GPU
jwst-cosmos run my_frame.png my_prompt.txt
```

It takes about twenty-one minutes per run and holds six GPU slices, roughly 34 GB of VRAM, so it is a real claim on the student GPU rather than a free action. It writes its own sidecar and puts output under `/data/scratch/$USER/`.

Prefer the service in section 1 for anything at volume. Reach for `jwst-cosmos` when you specifically want that checkpoint, or when you want content filtering, which it applies by default and the fast lane does not. Because the two lanes run different checkpoints, never mix their outputs inside one comparison.

## 9. Sharing It

Both groups share one engine, so a little coordination goes a long way.

- **Two requests run at once.** A third gets an immediate `429` telling you to retry rather than being silently queued behind someone's long clip. Treat a `429` as normal traffic control: wait a few seconds and try again.
- **Announce a batch.** About to send a few dozen requests? Say so in your group channel so the other team knows why things slowed down.
- **Back off on failure.** If a call times out or returns `429`, wait before retrying. Hammering a busy engine makes it slower for everyone including you.

## 10. Recording Your Results

Every generated artifact needs a small JSON beside it recording what produced it. A clip with no record of its settings cannot appear in the paper, for the same reason as every other number in this project.

Record the model id, the lane you used, the input frame path and its hash, the full prompt, every generation setting you sent, the wall clock, and the UTC timestamp. Keep outputs in your own scratch or group tree until they are a deliverable.

## 11. Troubleshooting

- **Permission denied reading the key file.** You are not in the Cosmos group yet. Request it per section 13.
- **Connection refused.** You are not on the workstation, or the service is stopped. Check `/proxy_health` from a workstation shell; if that fails too, the service is down.
- **401 on every call.** Your key is missing or wrong. Confirm `JWST_COSMOS_MEMBER_KEY` is actually set in the environment you are running in, which is a common surprise inside notebooks and containers.
- **404 with a list of allowed paths.** That route is not part of this lane. Only the model list and the still, clip and chat generation routes pass through.
- **503 mentioning a benchmark window.** The engine is deliberately stopped, most likely for a Group 3 edge measurement. Try later, and ask if it stays down.
- **429.** Two requests are already running. Retry shortly, per section 9.
- **413.** Your input frame is over the 64 MB limit.
- **A still ignores your prompt.** Either you left out the generation settings from section 3, or your subject is outside the model's domain, per section 5. Send a robot or vehicle prompt to tell the two apart: if that renders correctly, your code is fine and the subject is the problem.
- **A clip request returns 400 about a validation error.** The clip route takes form fields, not JSON. Use `data=` and `files=`, not `json=`.
- **Anything else.** Send the request you made and the response body to Arthur. Never include your key.

## 12. Reference Numbers

Measured on the running service. The numbers and their settings are in `/data/shared/cosmos3_reference_numbers.json`; cite that file rather than this table if a number reaches a report.

| Operation | Measured |
|---|---|
| Still, 640x640, 20 steps | 1.3 s |
| Still, 640x640, 50 steps | 2.1 s |
| Clip, 49 frames, 20 steps | 19.9 s |
| Clip, 121 frames, 50 steps | 90.7 s |

For context, NVIDIA publishes 137.50 s for that last operation on this class of hardware, so the lane runs comfortably faster than its own published reference. Add roughly a second for the local hop.

## 13. Requests

These need Arthur and none of them take long. Ask in your group channel or open an issue on your team's fork.

- [ ] **C-01** Add me to the Cosmos group, if `source /etc/jwst/cosmos-member.env` gives a permission error.
- [ ] **C-02** A quiet window on the edge box, for any Group 3 benchmark run that will be reported.
- [ ] **C-03** The other checkpoint served on the fast lane, if a study needs it at this speed.
- [ ] **C-04** Content filtering enabled on the fast lane, if a study requires filtered generation.
- [ ] **C-05** A higher concurrency cap or a second engine during a declared window, if one team's batch is starving the other.
