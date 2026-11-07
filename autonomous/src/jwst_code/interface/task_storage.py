"""Name and locate managed flight/learning results for Dashboard and CLI without moving old artifacts."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import hashlib
import os
from pathlib import Path
import re
import secrets
import shutil
import sys
import time
from zoneinfo import ZoneInfo

from autonomous.evaluation.artifact_io import atomic_json, read_json
from gpu.slurm_jobs import current_user


TASK_TIMEZONE = ZoneInfo("America/New_York")
FLIGHT_LABEL = r"(?:scripted|ppo_nbv|vp_policy|ppo|bc)_(?:headless|webrtc)"
LEARNING_LABEL = r"bc_(?:optimize|collect|train|dagger|validate|pipeline)"
RECORD_NAMES = {"flight": "comparison.json", "learning": "request.json"}
SCRATCH_ROOT = Path('/data/scratch')  # Exists on the lab workstation only.


def default_output_root(project_root=None, *, environ=None):
    """Share workstation scratch, else the project's output; honor legacy overrides without moving their contents."""
    environment = os.environ if environ is None else environ
    override = next((environment[name] for name in ('JWST_OUTPUT_ROOT', 'JWST_DASHBOARD_ROOT', 'JWST_CLI_ROOT')
                     if environment.get(name)), None)
    if override:
        return override
    if sys.platform == 'linux' and os.path.isdir(SCRATCH_ROOT):
        return str(SCRATCH_ROOT / current_user() / 'jwst_output')
    project = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
    return str(project / 'output')


def group2_run_paths(root, run_id, controller='scripted', *, option='optionA'):
    """Resolve shared delivery defaults for managed or standalone identities without creating directories."""
    if option not in {'optionA', 'optionB', 'both'}:
        raise ValueError('Unknown Group 2 delivery option')
    if (not isinstance(run_id, str) or not re.fullmatch(r'[A-Za-z0-9_.-]+', run_id)
            or run_id in {'.', '..'}):
        raise ValueError('Group 2 output requires a safe run ID')
    if controller not in {'scripted', 'bc', 'ppo', 'ppo_nbv', 'vp_policy'}:
        raise ValueError('Unknown Group 2 source controller')
    base = Path(root).expanduser().resolve() / 'group2' / ('optionA' if option == 'both' else option)
    return {'auto_capture': base / 'auto_capture' / run_id,
            'manual_capture': base / 'manual_capture' / run_id,
            'u2_handoff': base.parent / 'optionA/u2_handoff' / controller / run_id}


@contextmanager
def exclusive_file(path, *, message="This dashboard is already being started or served; retry shortly."):
    """Hold a nonblocking POSIX lock throughout a shared submission, model export or API service lifetime."""
    import fcntl

    with Path(path).open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(message) from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


class TaskStorage:
    """Own result layout, safe historical lookup and atomic creation; never run or schedule jobs."""

    def __init__(self, root, *, layout="dashboard", include_history=True):
        """Resolve a root without creating it, so CLI previews and history reads remain read-only."""
        if layout not in {"dashboard", "cli"}:
            raise ValueError("Unknown task output layout")
        self.root = Path(root).expanduser().resolve()
        self.layout = layout
        self.include_history = bool(include_history)

    @property
    def learning_root(self):
        """Return the destination for new learning tasks and their artifact registry."""
        return self._checked(self.root / 'bc/learning')

    @property
    def model_root(self):
        """Return the separate directory for complete reusable BC model bundles."""
        return self._checked(self.root / 'bc/model')

    @property
    def profile_root(self):
        """Keep resource measurements separate from flights and learning artifacts."""
        return self._checked(self.root / 'gpu/profiles')

    @property
    def history_roots(self):
        """Read former default locations only for the corresponding personal default output root."""
        roots = [self.root]
        if not self.include_history:
            return roots
        if sys.platform == 'linux':
            scratch = Path('/data/scratch') / current_user()
            if self.root == (scratch / 'jwst_output').resolve():
                roots.extend((scratch / 'jwst_dashboard', scratch / 'cli'))
        elif self.root == (Path(__file__).resolve().parents[1] / 'output').resolve():
            roots.append(self.root / 'cli')
        return list(dict.fromkeys(path.absolute() for path in roots))

    def capture_root(self, task_id, kind='auto_capture', *, option='optionA'):
        """Resolve a Scripted flight's shared capture directory without creating empty image folders."""
        if kind not in {'auto_capture', 'manual_capture'}:
            raise ValueError('Unknown capture kind')
        return self._scripted_group2_root(task_id, kind, option=option)

    def handoff_root(self, task_id):
        """Keep passive U2 records beside captures, independent of image cadence or retention."""
        pattern = rf'[0-9]{{8}}_[0-9]{{4}}_(?P<label>(?:scripted|bc)_(?:headless|webrtc)|{LEARNING_LABEL})_[0-9]{{4}}'
        match = re.fullmatch(pattern, task_id) if isinstance(task_id, str) else None
        if match is None:
            raise ValueError('U2 records require a managed Scripted/BC flight or BC learning ID')
        policy = match['label'].split('_', 1)[0]
        return self._checked(group2_run_paths(self.root, task_id, policy)['u2_handoff'])

    def handoff_packages(self, task_id):
        """Present existing delivery manifests without reading flight streams or following linked directories."""
        roots = []
        for history_root in self.history_roots:
            storage = TaskStorage(history_root, include_history=False)
            try:
                roots.append((storage.handoff_root(task_id), 'optionA', 'current'))
                current = storage.handoff_root(task_id)
                roots.append((history_root / 'group2/u2_handoff' / current.parent.name / task_id, None, 'legacy'))
            except ValueError:
                pass  # Older identities may still have run-local packages.
        for kind in ('flight', 'learning'):
            try:
                directory = self.directory(task_id, kind)
                if directory.is_dir():
                    roots.append((directory / 'u2_handoff', None, 'legacy'))
            except ValueError:
                pass
        packages, pending, seen = [], [], set()
        for root, option, layout in roots:
            if root not in seen and root.is_dir():
                self.history_boundary(root)
                pending.append((root, root, option, layout))
                seen.add(root)
        pending.reverse()
        while pending:
            directory, root, option, layout = pending.pop()
            relative = directory.relative_to(root)
            entry = {'path': str(directory), 'relative_path': relative.as_posix(),
                     'option': option, 'layout': layout,
                     'stage': relative.parts[0] if relative.parts and relative.parts[0] in
                     {'train', 'dagger', 'validate'} else None}
            try:
                self._checked(directory, boundary=root)
                manifest_path = self._checked(directory / 'manifest.json', boundary=root)
                manifest = read_json(manifest_path)
                schema = (manifest.get('package_schema') or manifest.get('schema')) if isinstance(manifest, dict) else None
                if schema in {'group3-u2-native-package-v1', 'group3-u2-native-package-v2', 'group3-u2-collection-v1'}:
                    packages.append({**entry, 'status': manifest.get('status', 'unknown'),
                                     'finalized': manifest.get('finalized', False), 'error': manifest.get('error', '')})
                    if schema in {'group3-u2-native-package-v1', 'group3-u2-native-package-v2'}:
                        continue
                pending.extend((path, root, option, layout) for path in sorted(directory.iterdir(), reverse=True)
                               if path.is_dir() and not path.is_symlink()
                               and path.name not in {'flight_records', 'tools'})
            except (OSError, ValueError) as exc:
                packages.append({**entry, 'status': 'unavailable', 'finalized': False, 'error': str(exc)})
        return packages

    def _scripted_group2_root(self, task_id, kind, *, option='optionA'):
        """Validate one managed Scripted identity before resolving its cross-team result directory."""
        if not isinstance(task_id, str) or not re.fullmatch(
                rf'[0-9]{{8}}_[0-9]{{4}}_scripted_(?:headless|webrtc)_[0-9]{{4}}', task_id):
            raise ValueError('New Group 2 records require a managed Scripted flight ID')
        return self._checked(group2_run_paths(self.root, task_id, option=option)[kind])

    def history_boundary(self, path):
        """Return the allowed current or historical root containing an unlinked managed path."""
        path = Path(path).absolute()
        root = next((root for root in sorted(self.history_roots, key=lambda value: len(value.parts), reverse=True)
                     if path.is_relative_to(root)), None)
        if root is None:
            raise ValueError('Path is outside managed output history')
        self._checked(path, boundary=root)
        return root

    def models(self):
        """Discover complete published bundles only; training checkpoints remain inside learning tasks."""
        for info in self.model_root.glob('*/model_info.json'):
            folder = self._checked(info.parent)
            if all(self._checked(folder / name).is_file()
                   for name in ('policy.pt', 'training_report.json', 'bc_run_config.json')):
                yield folder

    def publish_model(self, source_dir, *, stage, task_id):
        """Export one immutable model bundle with provenance; never replace an earlier stage's model."""
        source = Path(source_dir).resolve(strict=True)
        if stage not in {'train', 'dagger', 'validate'}:
            raise ValueError('Only a trained or refined BC model can be published')
        self.directory(task_id, 'learning')  # Validate the managed task identifier.
        destination = self._checked(self.model_root / f'{task_id}_{stage}')
        required = ('policy.pt', 'training_report.json', 'bc_run_config.json')
        if not source.is_dir() or any(not (source / name).is_file() or (source / name).is_symlink()
                                      for name in required):
            raise ValueError('Model publication requires weights, report and playback configuration')
        source_hashes = {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in required}
        if destination.exists():
            info = read_json(destination / 'model_info.json', {})
            if (info.get('source_directory') == str(source) and info.get('stage') == stage
                    and info.get('source_sha256') == source_hashes):
                return destination
            raise ValueError('A different model already owns this publication ID')
        self.model_root.mkdir(parents=True, exist_ok=True)
        temporary = self._checked(self.model_root / f'.{destination.name}_{secrets.token_hex(4)}')
        temporary.mkdir()
        try:
            for name in (*required, 'training_progress.json', 'learning_context.json', 'automl_search.json'):
                path = source / name
                if path.is_file():
                    if path.is_symlink():
                        raise ValueError('Model publication cannot follow linked bundle files')
                    shutil.copyfile(path, temporary / name)
            config = read_json(temporary / 'bc_run_config.json')
            config['checkpoint'] = str(destination / 'policy.pt')
            atomic_json(temporary / 'bc_run_config.json', config)
            search = read_json(temporary / 'automl_search.json')
            if search is not None:
                search.setdefault('candidate_root', str(source / 'candidates'))
                atomic_json(temporary / 'automl_search.json', search)
            atomic_json(temporary / 'model_info.json', {
                'schema': 'jwst-bc-model-info-v1', 'task_id': task_id, 'stage': stage,
                'source_directory': str(source), 'created_at': time.time(), 'validation_status': 'unvalidated',
                'source_sha256': source_hashes,
            })
            self._checked(destination)
            temporary.rename(destination)
        finally:
            # Only our unpublished flat temporary bundle is disposable; original results are never removed.
            if temporary.exists():
                for path in temporary.iterdir():
                    path.unlink()
                temporary.rmdir()
        return destination

    def record_model_validation(self, model_dir, comparison_path, qualified):
        """Register backend-specific receipts; model checks (CPU compatibility, region checks) never replace
        main qualification, and each records its own purpose slot that the capability status reads."""
        from autonomous.behavior_cloning.workflow import MODEL_CHECK_PURPOSES

        comparison = self._checked(Path(comparison_path).absolute())
        if not comparison.is_file():
            raise ValueError('Validation comparison receipt is missing')
        result = read_json(comparison, {})
        purpose = result.get('purpose', 'training')
        backend = result.get('flight_backend', 'unknown')
        if (purpose not in {'training', *MODEL_CHECK_PURPOSES}
                or backend not in {'gpu_batch', 'process', 'unknown'}):
            raise ValueError('Validation receipt has an unsupported purpose or flight backend')
        if not isinstance(qualified, bool):
            raise ValueError('Validation status requires a Boolean outcome')
        model = Path(model_dir).absolute()
        if purpose != 'training' and model.parent != self.model_root:
            return  # Imported models stay immutable; the owned task retains the separate comparison.
        model = self._checked(model)
        if model.parent != self.model_root:
            raise ValueError('Validation status requires a published model')
        info = read_json(model / 'model_info.json')
        if not info:
            raise ValueError('Published model metadata is missing')
        receipt = {'status': 'qualified' if qualified else 'failed', 'comparison': str(comparison),
                   'validated_at': time.time()}
        info.setdefault('validations', {}).setdefault(purpose, {})[backend] = receipt
        if purpose == 'training':
            info.update(validation_status=receipt['status'], validation_comparison=str(comparison),
                        validated_at=receipt['validated_at'], validation_backend=backend)
        atomic_json(model / 'model_info.json', info)

    def create(self, kind, label):
        """Reserve a minute-stamped directory atomically; retry numeric suffixes on collisions."""
        stamp = datetime.now(TASK_TIMEZONE).strftime("%Y%m%d_%H%M")
        for _ in range(128):
            task_id = f"{stamp}_{label}_{secrets.randbelow(10000):04d}"
            directory = self.directory(task_id, kind)
            directory.parent.mkdir(parents=True, exist_ok=True)
            self._checked(directory)
            try:
                directory.mkdir()
            except FileExistsError:
                continue
            return task_id, directory
        raise RuntimeError("Could not reserve a unique task ID; retry the submission")

    def directory(self, task_id, kind):
        """Resolve new or legacy IDs, rejecting ambiguous copies, links and paths outside the root."""
        label_pattern = FLIGHT_LABEL if kind == "flight" else LEARNING_LABEL if kind == "learning" else None
        if label_pattern is None:
            raise ValueError("Unknown task kind")
        match = (re.fullmatch(rf"[0-9]{{8}}_[0-9]{{4}}_({label_pattern})_[0-9]{{4}}", task_id)
                 if isinstance(task_id, str) else None)
        legacy = isinstance(task_id, str) and re.fullmatch(r"[a-f0-9]{32}", task_id)
        if match is None and not legacy:
            raise ValueError("Invalid run ID" if kind == "flight" else "Invalid learning job ID")
        candidates = []
        for root in self.history_roots:
            if kind == 'learning':
                parents = [root / 'bc/learning', root / 'learning', root / 'headless/bc']
            elif match:
                policy, mode = match[1].split('_')
                prefix = root / policy if policy == 'scripted' else root / policy / 'flights'
                other = 'cli' if self.layout == 'dashboard' else 'dashboard'
                parents = [prefix / self.layout / mode, prefix / other / mode, root / mode / policy, root]
            else:
                parents = [root]
            candidates.extend(self._checked(parent / task_id, boundary=root)
                              for parent in dict.fromkeys(parents))
        existing = [path for path in candidates if path.exists()]
        if len(existing) > 1:
            raise ValueError("Ambiguous task ID: multiple result directories exist")
        return existing[0] if existing else candidates[0]

    def records(self, kind):
        """Find only managed records at known depths; never scan datasets or checkpoint subtrees."""
        if kind == "flight":
            patterns = ('scripted/*/*/*/comparison.json', 'bc/flights/*/*/*/comparison.json',
                        'ppo/flights/*/*/*/comparison.json', '*/comparison.json',
                        'headless/*/*/comparison.json', 'webrtc/*/*/comparison.json')
        elif kind == "learning":
            patterns = ('bc/learning/*/request.json', 'learning/*/request.json', 'headless/bc/*/request.json')
        else:
            raise ValueError("Unknown task kind")
        seen = set()
        for root in self.history_roots:
            for pattern in patterns:
                for path in root.glob(pattern):
                    if path in seen:
                        continue
                    directory = self.directory(path.parent.name, kind)
                    if directory != path.parent:
                        raise ValueError('Task record is outside its declared layout')
                    seen.add(path)
                    yield self._checked(path, boundary=root)

    def artifact_registries(self):
        """Include existing Dashboard and CLI learning registries without relocating artifact paths."""
        return [self._checked(root / relative / 'artifacts.json', boundary=root)
                for root in self.history_roots for relative in ('bc/learning', 'learning', 'headless/bc')]

    def _checked(self, path, *, boundary=None):
        """Reject symlink/junction traversal in every managed path component beneath this root."""
        boundary = self.root if boundary is None else boundary
        current = boundary
        if current.is_symlink() or (hasattr(current, 'is_junction') and current.is_junction()):
            raise ValueError('Task root contains a link or junction')
        for part in path.relative_to(boundary).parts:
            current = current / part
            if current.is_symlink() or (hasattr(current, "is_junction") and current.is_junction()):
                raise ValueError("Task path contains a link or junction")
        if not path.resolve().is_relative_to(boundary.resolve()):
            raise ValueError("Task path escapes its root")
        return path
