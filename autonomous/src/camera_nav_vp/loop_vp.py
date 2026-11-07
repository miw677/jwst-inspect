"""His mission loop (camera_nav/oa/loop.py, left as it is) flying our viewpoint policy (vp_producer) instead of his
frozen PPO (NAV_INTEGRATION_PLAN step 4; Gwen, 2026-11-06: "we can update it and just have it on a different file").

Everything else is his loop's: the plant, navigation, controller, supervisor, clearance guard, science captures,
capture ledger, return and skip rules and scoring. Two hooks change, both here: oa.oldstack.load_policy_producer
returns our producer (vp_producer.build_producer), and each committed science capture's image goes to the producer's
take_view, so the policy reads the mission's own images. Its decisions (each one's reason, the views taken) and the
features it read go to <out>/vp_decisions.jsonl and <out>/vp_views.jsonl beside his logs. These missions are ours:
his runtime's admission does not cover them.

    python loop_vp.py --vp-policy P.pt [P2.pt ...] --vp-features F.npz --vp-model M --vp-segmenter S
        [--vp-seed 0] [--vp-variant raster] [--vp-device cpu] <oa.loop arguments, --out included>
In the mission container (jobs/fly_vp.sbatch) his code is /root/v3; this folder and a checkout's jwst_code (the
viewpoint policy and the segmenters) are mounted beside it and put on PYTHONPATH.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], add_help=False)
    parser.add_argument("--vp-policy", type=Path, nargs="+", required=True, help="checkpoints; several: seed ensemble")
    parser.add_argument("--vp-features", type=Path, required=True, help="the features npz the policy trained on")
    parser.add_argument("--vp-model", required=True, help="the model name in that npz")
    parser.add_argument("--vp-segmenter", type=Path, required=True, help="snapshot or ensemble manifest")
    parser.add_argument("--vp-seed", type=int, default=0)
    parser.add_argument("--vp-variant", default="raster")
    parser.add_argument("--vp-device", default="cpu")
    ours, rest = parser.parse_known_args(argv)
    import oa.loop as L                                   # his loop; importing it sets up his runtime's paths
    from vp_producer import VIEWS, build_producer

    holder, kept = {}, {}
    producer = build_producer(L.S.ATLAS_DIR, ours.vp_features, ours.vp_model, ours.vp_policy, ours.vp_segmenter,
                              seed=ours.vp_seed, variant=ours.vp_variant, device=ours.vp_device,
                              position=lambda: holder["nav"]._lease["n"].position_J_m,
                              last_view=lambda: holder["nav"].actor.last_view)
    if producer.views != VIEWS:
        raise SystemExit(f"his task has {VIEWS} views; {L.S.ATLAS_DIR} gives {producer.views}")
    views_read = []
    L.S.load_policy_producer = lambda device: producer
    build = L.build

    def build_reading_views(args, plant, wrapped):
        nav, actor, atlas, body = build(args, plant, wrapped)
        holder["nav"] = nav
        capture, commit = actor.capture, nav.commit_science

        def capture_keeping_the_image(rgb, *more, **named):
            kept["rgb"] = rgb
            return capture(rgb, *more, **named)

        def commit_then_read(request_id, *, success, evidence):
            result = commit(request_id, success=success, evidence=evidence)
            if success and result.get("failure") is None:
                view = producer.dispatched
                views_read.append({"view": int(view), "features": producer.take_view(view, kept.pop("rgb"))})
            return result

        actor.capture = capture_keeping_the_image
        nav.commit_science = commit_then_read
        return nav, actor, atlas, body

    L.build = build_reading_views
    out = Path(rest[rest.index("--out") + 1]) if "--out" in rest else None
    try:
        return L.main(rest)
    finally:
        if out is not None and out.is_dir():
            for name, rows in (("vp_decisions.jsonl", producer.records), ("vp_views.jsonl", views_read)):
                (out / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
