"""Validate or rerender exact recorded world and inspector packets in an identified native session."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from control import SessionClient, response_failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-sequence", required=True, type=Path, help="retained encounter sequence manifest")
    parser.add_argument("--validate-only", action="store_true", help="verify frame metadata custody without native actions")
    parser.add_argument("--connection", type=Path, help="identified native connection.json")
    parser.add_argument("--session", help="expected native session identifier")
    parser.add_argument("--resume", help="new replay sequence identifier; completed rerenders are verified and skipped")
    parser.add_argument(
        "--asset", type=Path, help="verified adapter manifest whose exterior replaces the recorded one; its physical engineering must equal the recorded record"
    )
    parser.add_argument("--compose-tail", type=Path, action="append", help="continued sequence to join to the rerendered prefix, in order when repeated; the last must carry encounter completion; uses CUDA coverage in an allocation")
    parser.add_argument("--parent-checkpoint", type=Path, help="immutable accepted checkpoint before source transition")
    parser.add_argument("--transition-checkpoint", type=Path, help="zero-step initialized checkpoint on the validated new implementation")
    parser.add_argument("--equivalence", type=Path, help="passed source equivalence receipt")
    parser.add_argument("--output", type=Path, help="new composed sequence directory under the private attempt")
    args = parser.parse_args()
    package = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(package / "src"))
    if args.compose_tail:
        from observatory.recording_replay import compose_sequences

        if (
            args.validate_only
            or args.connection
            or args.session
            or args.resume
            or args.asset
            or not all((args.parent_checkpoint, args.transition_checkpoint, args.equivalence, args.output))
        ):
            parser.error("composition requires parent/transition checkpoints, equivalence and output without native or validate-only options")
        compose_sequences(args.source_sequence, args.compose_tail, args.parent_checkpoint, args.transition_checkpoint, args.equivalence, args.output)
        return
    if args.validate_only:
        from observatory.recording_replay import RecordedComposite

        source = RecordedComposite(args.source_sequence)
        print(
            json.dumps(
                {
                    "source": str(source.manifest_path),
                    "sha256": source.manifest_sha256,
                    "frames": len(source.frames),
                    "requested_frames": source.record["count"],
                    "first_et": source.frames[0]["frame"]["et"],
                    "last_et": source.frames[-1]["frame"]["et"],
                    "native_actions": False,
                },
                indent=2,
            )
        )
        return
    if args.connection is None or args.session is None:
        parser.error("native rerender requires --connection and --session")
    module = package / "src/observatory/recording_replay.py"
    expected = hashlib.sha256(module.read_bytes()).hexdigest()
    code = (
        "import json\nfrom observatory.runtime import Runtime\nfrom observatory.common import sha256\n"
        "from observatory import recording_replay\n"
        f"if sha256(recording_replay.__file__) != {expected!r}: raise RuntimeError('recorded replay requires the maintained source in a fresh native session')\n"
        f"print(json.dumps(recording_replay.start_replay(Runtime.active_instance, {str(args.source_sequence.resolve())!r}, resume={args.resume!r}, asset={str(args.asset.resolve()) if args.asset else None!r})))\n"
    )
    with SessionClient(args.connection, session=args.session) as client:
        response = client.command("simulation.execute_script", {"code": code})
    print(json.dumps(response, indent=2))
    if response_failed(response):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
