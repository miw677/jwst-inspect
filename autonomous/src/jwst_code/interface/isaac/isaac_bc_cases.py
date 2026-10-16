"""Publish immutable BC case outputs at the shared native loop's completed-episode boundary.

The ordinary launcher owns Kit, one environment and its normal episode resets. This adapter only freezes
already-recorded outputs; it never creates a stage, advances physics or implements a flight rule.
"""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import shutil
import signal
import sys

from autonomous.evaluation.artifact_io import atomic_json, read_json


class ProcessCasePublisher:
    """Associate each native episode with a stable planned case and publish its completion marker last."""

    def __init__(self, request_path, plan):
        """Verify the exact grouped plan before accepting any output from this native child."""
        self.request = read_json(request_path)
        if (self.request.get('schema') != 'jwst-bc-process-cases-v2'
                or self.request.get('plan') != plan
                or len(self.request.get('cases', [])) != len(plan['scenarios'])):
            raise ValueError('Native case request does not match the flight plan')
        self.cases = self.request['cases']
        from autonomous.behavior_cloning.workflow_checkpoint import runtime_identity

        actual_runtime = {'executable': os.path.abspath(sys.executable), 'runtime': runtime_identity()}
        if self.request.get('native_runtime') != actual_runtime:
            raise ValueError('Native runtime changed after checkpointed case preparation')
        self.previous_handlers = {}

    def install_stop_handlers(self):
        """Translate native termination/preemption into the existing cooperative control-boundary stop."""
        def request_stop(signum, frame):
            os.environ['JWST_BC_STOP_REQUESTED'] = '1'

        for name in ('SIGTERM', 'SIGINT', 'SIGUSR1'):
            if hasattr(signal, name):
                signum = getattr(signal, name)
                self.previous_handlers[signum] = signal.signal(signum, request_stop)

    def close(self):
        """Restore application-owned signal handlers after this flight releases its checkpoint publisher."""
        for signum, previous in self.previous_handlers.items():
            signal.signal(signum, previous)
        self.previous_handlers.clear()

    def publish(self, episode, *, recorder, learning, controller, mission):
        """Snapshot finalized metrics and one dataset shard without closing the ongoing native flight."""
        case = self.cases[episode - 1]
        attempt = Path(case['attempt'])
        identity = read_json(attempt / 'case_identity.json')
        if identity != {'fingerprint': self.request['fingerprint'], 'index': case['index']}:
            raise ValueError('Native case identity changed before publication')
        metrics = attempt / 'flight/metrics'
        recorder.export_episode(episode, metrics)
        atomic_json(metrics / 'flight_assessment.json', learning.assessment_report(controller, mission,
                                                                                 episode=episode), nonfinite='error')
        if learning.demonstrations is not None:
            source = learning.demonstrations
            manifest = deepcopy(source.manifest)
            entries = [entry for entry in manifest['episodes'] if entry['episode'] == episode]
            if len(entries) != 1 or not entries[0]['completed']:
                raise ValueError('Completed native episode has no complete demonstration shard')
            dataset = attempt / 'dataset'
            dataset.mkdir()
            filename = entries[0]['file']
            with (source.directory / filename).open('rb') as incoming, (dataset / filename).open('xb') as output:
                shutil.copyfileobj(incoming, output)
                output.flush()
                os.fsync(output.fileno())
            manifest.update(status='completed', episodes=entries)
            atomic_json(dataset / 'manifest.json', manifest, nonfinite='error', sort_keys=True)
        atomic_json(attempt / 'case_completed.json', identity)
