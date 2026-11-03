"""Display a hash-pinned completed evidence summary; never recompute image scores."""
import argparse
import hashlib
import json
from pathlib import Path

SELECTED_WEIGHTS = "5eb346a8df1013a319d7eacef62c4b02be38e2f34e4b2688d80098dd29753dee"


def render_summary(result: dict) -> str:
    if result.get("schema") != "qualified63-sameflight-paired-plus-actual-v1":
        raise ValueError("Expected the completed all63 interpretation schema")
    if result.get("primary_captures") != 63 or not result.get("all_frames_included"):
        raise ValueError("The declared all63 cohort must remain intact")
    if result["models"]["candidate_native020"]["weights_sha256"] != SELECTED_WEIGHTS:
        raise ValueError("Updated model identity differs")
    previous = result["actual_onboard"]["baseline_mixed004"]["pooled"]
    updated = result["actual_onboard"]["candidate_cached_deployed"]["pooled"]
    rows = ["| Image condition | Previous core | Updated core | Previous bus | Updated bus |",
            "|---|---:|---:|---:|---:|"]
    conditions = [("Actual onboard RGB", previous, updated)]
    for arm in ("rt", "pt"):
        conditions.append((arm.upper(), result["models"]["baseline_mixed004"]["pooled"][arm],
                           result["models"]["candidate_native020"]["pooled"][arm]))
    for name, baseline, candidate in conditions:
        rows.append(f"| {name} | {baseline['mIoU_core']:.6f} | {candidate['mIoU_core']:.6f} | "
                    f"{baseline['per_class']['bus']['IoU']:.6f} | {candidate['per_class']['bus']['IoU']:.6f} |")
    gaps = result["signed_core_gap_RT_minus_PT"]
    rows += ["", f"Signed RT-minus-PT core gap: {gaps['baseline_mixed004']:+.6f} to "
             f"{gaps['candidate_native020']:+.6f}.", "", result["scope"], "",
             "This command displays retained numbers. It does not repeat inference, score pixels, "
             "select a model, render images or qualify a flight."]
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--sha256", required=True, help="Externally retained result-file SHA256")
    args = parser.parse_args()
    data = args.results.read_bytes()
    if hashlib.sha256(data).hexdigest() != args.sha256:
        raise ValueError("Evidence file differs from its external pin")
    print(render_summary(json.loads(data)))


if __name__ == "__main__":
    main()
