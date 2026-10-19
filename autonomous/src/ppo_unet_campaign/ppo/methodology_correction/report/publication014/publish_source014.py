"""Root-only ordinary scoped sponsor publication, run in the owned isolated checkout.

This file contains no SSH wrapper or upload. --validate-capsule performs local
checks only. --execute uses existing Git/SSH credentials without changing branch,
remote, hooks or signing. A failed/uncertain attempt is preserved; never retry
blindly. No force push, PR, main/default-branch mutation or team repository update.
"""
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess

PREFIX = 'autonomous/src/ppo_unet_campaign/ppo/methodology_correction'
DOC = 'autonomous/docs/ppo_unet_campaign/ppo_methodology_correction014'
BRANCH = 'ccoffrant/ppo-unet-source-wrapup-20261018'
REMOTE = 'git@gitlab.com:nvidia-harvard/jwst_inspect-autonomous.git'
STATE = 'ACTUAL_ACCEPTED_INPUTS_BOUND_SOURCE_BYTES_FROZEN'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def owned(name):
    require(isinstance(name, str) and name and '\\' not in name and ':' not in name,
            'Portable destination required')
    p = PurePosixPath(name)
    require(not p.is_absolute() and all(x not in ('', '.', '..') for x in name.split('/')),
            'Unsafe destination')
    require(name.startswith(PREFIX + '/') or name.startswith(DOC + '/'), 'Unowned destination')
    return p


def check_capsule(capsule, expected):
    index = capsule / 'PUBLICATION-INPUTS-014.json'
    require(re.fullmatch('[a-f0-9]{64}', expected or '') is not None, 'Exact publication-input SHA256 required')
    require(index.is_file() and not index.is_symlink() and sha(index) == expected, 'Publication index pin differs')
    d = read(index)
    require(d['schema'] == 'ppo-scoped-publication014-v1' and d['state'] == STATE, 'Not a final accepted capsule')
    require(d['branch'] == BRANCH and d['remote'] == REMOTE and d['source_prefix'] == PREFIX
            and d['docs_prefix'] == DOC and d['team_repository_of_record_updated'] is False, 'Scope differs')
    rows = d['files']
    require(len(rows) == len({x['path'] for x in rows}) and 1 <= len(rows) <= 100, 'Invalid source whitelist')
    payload = capsule / 'payload'
    require(payload.is_dir() and not payload.is_symlink(), 'Missing payload')
    actual = set()
    for p in payload.rglob('*'):
        require(not p.is_symlink(), 'Payload symbolic link excluded')
        if p.is_file():
            actual.add(p.relative_to(payload).as_posix())
    require(actual == {x['path'] for x in rows}, 'Payload differs from exact whitelist')
    total = 0
    for row in rows:
        owned(row['path'])
        p = payload / row['path']
        require(p.stat().st_size == row['bytes'] and sha(p) == row['sha256'], 'Payload byte pin differs: ' + row['path'])
        content = p.read_bytes()
        require(len(content) <= 2_000_000 and b'\x00' not in content, 'Non-source payload')
        content.decode('utf-8-sig')
        total += len(content)
    require(total <= 5_000_000, 'Capsule is not small')
    for prefix in (PREFIX, DOC):
        require((payload / prefix / '.gitattributes').read_bytes() == b'* -text\n', 'Frozen-byte attributes required')
    mref = d['source_manifest']
    require(mref['path'] == PREFIX + '/SOURCE-MANIFEST-014.json', 'Wrong source manifest destination')
    require(sha(payload / mref['path']) == mref['sha256'], 'Source manifest pin differs')
    manifest = read(payload / mref['path'])
    require(manifest['state'] == STATE and manifest['bindings'] == d['bindings'], 'Manifest/final binding differs')
    require(manifest['files'] == [x for x in rows if x['path'] != mref['path']], 'Manifest whitelist differs')
    require(d['bindings']['selected_weights'], 'Actual selected weights required')
    return d, {x['path']: x for x in rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--validate-capsule', action='store_true')
    mode.add_argument('--execute', action='store_true')
    parser.add_argument('--capsule', required=True, type=Path)
    parser.add_argument('--publication-inputs-sha256', required=True)
    parser.add_argument('--checkout', type=Path)
    parser.add_argument('--expected-parent')
    parser.add_argument('--receipt-dir', type=Path)
    parser.add_argument('--ssh-identity', type=Path, help='Existing identity only; never copied or printed')
    args = parser.parse_args()
    capsule = args.capsule.resolve()
    d, rows = check_capsule(capsule, args.publication_inputs_sha256)
    if args.validate_capsule:
        print(json.dumps(dict(capsule_bytes_verified=True, exact_files=len(rows), git_performed=False)))
        return
    require(args.checkout and args.receipt_dir, 'Checkout and fresh external receipt directory required')
    require(re.fullmatch('[a-f0-9]{40}', args.expected_parent or '') is not None,
            'Fresh explicit current parent required after Node publication')
    checkout = args.checkout.resolve()
    receipts = args.receipt_dir.resolve()
    require(checkout.is_dir() and checkout.name == 'gitlab-source-wrapup-20261018', 'Wrong owned isolated checkout')
    require(not receipts.is_relative_to(checkout) and not receipts.exists(), 'Fresh external receipt directory required')
    require(not capsule.is_relative_to(checkout), 'Capsule must remain outside checkout')
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'IdentitiesOnly=yes']
    if args.ssh_identity:
        identity = args.ssh_identity.resolve()
        require(identity.is_file() and not identity.is_symlink(), 'Existing SSH identity unavailable')
        ssh += ['-i', str(identity)]
    env = os.environ.copy()
    env.update(GIT_TERMINAL_PROMPT='0', GCM_INTERACTIVE='Never', SSH_ASKPASS_REQUIRE='never',
               GIT_LFS_SKIP_SMUDGE='1', GIT_SSH_COMMAND=shlex.join(ssh))

    def git(*tokens, data=None, timeout=180):
        # No shell, config overrides, hook bypasses or automatic retries.
        result = subprocess.run(['git', '-C', str(checkout), *tokens], input=data,
                                stdin=subprocess.DEVNULL if data is None else None,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=timeout)
        if result.returncode:
            # Preserve exact diagnostics externally, including failures after commit.
            if receipts.exists():
                write(receipts / ('failure-' + str(len(list(receipts.iterdir()))) + '.json'),
                      dict(command=['git', *tokens], exit=result.returncode,
                           stdout=result.stdout.decode('utf-8', 'replace'),
                           stderr=result.stderr.decode('utf-8', 'replace')))
            raise ValueError('Git failed; preserved state, do not retry blindly: ' + tokens[0])
        return result.stdout

    def textgit(*tokens):
        return git(*tokens).decode().strip()

    require(Path(textgit('rev-parse', '--show-toplevel')).resolve() == checkout, 'Checkout root differs')
    require(textgit('branch', '--show-current') == BRANCH, 'Wrong branch')
    require(textgit('rev-parse', 'HEAD') == args.expected_parent, 'Fresh parent differs')
    require(textgit('remote', 'get-url', '--all', 'origin') == REMOTE, 'Wrong or multiple origin URLs')
    require(textgit('remote', 'get-url', '--push', '--all', 'origin') == REMOTE, 'Wrong push URL')
    require(not git('status', '--porcelain=v1', '--untracked-files=all'), 'Working tree/index is not clean')
    require(textgit('config', 'user.name') and textgit('config', 'user.email'), 'Existing author identity required')
    require(textgit('ls-remote', '--heads', 'origin', 'refs/heads/' + BRANCH).split() ==
            [args.expected_parent, 'refs/heads/' + BRANCH], 'Remote branch differs from fresh parent')
    # The executing agent inspects these effective values and actual hook source
    # immediately before invocation, deciding whether the existing mechanisms can
    # run without a dialog. This records observations, never disables a mechanism
    # and does not introduce an approval/receipt gate.
    observed_config = {}
    for key in ('commit.gpgsign', 'gpg.program', 'gpg.format', 'gpg.ssh.program',
                'gpg.x509.program', 'user.signingkey', 'core.hooksPath'):
        result = subprocess.run(['git', '-C', str(checkout), 'config', '--get', key],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, env=env, timeout=30)
        require(result.returncode in (0, 1), 'Unable to inspect effective commit config: ' + key)
        observed_config[key] = result.stdout.decode().strip() if result.returncode == 0 else None
    hooks_path = Path(observed_config['core.hooksPath']) if observed_config['core.hooksPath'] else Path(textgit('rev-parse', '--git-path', 'hooks'))
    if not hooks_path.is_absolute():
        hooks_path = checkout / hooks_path
    observed_hooks = []
    for name in ('post-index-change', 'pre-commit', 'prepare-commit-msg', 'commit-msg',
                 'post-commit', 'pre-push', 'pre-auto-gc'):
        hook = hooks_path / name
        if hook.exists():
            require(hook.is_file(), 'Hook is not an inspectable regular file: ' + name)
            observed_hooks.append(dict(name=name, sha256=sha(hook), bytes=hook.stat().st_size,
                                       executable=os.access(hook, os.X_OK), symbolic_link=hook.is_symlink()))
    # Both owned destination trees must be entirely new, even if ignored.
    for prefix in (PREFIX, DOC):
        target = checkout / prefix
        require(not target.exists() and not target.is_symlink(), 'Owned destination already exists')
        for parent in target.parents:
            if parent == checkout:
                break
            require(not parent.is_symlink(), 'Checkout ancestor symbolic link excluded')
    receipts.mkdir(parents=True)
    intent = dict(schema='ppo-publication-intent014-v1', branch=BRANCH, remote=REMOTE,
                  parent=args.expected_parent, publication_inputs_sha256=args.publication_inputs_sha256,
                  source_manifest_sha256=d['source_manifest']['sha256'], bindings=d['bindings'],
                  files=d['files'], utc=datetime.now(timezone.utc).isoformat(),
                  observed_commit_mechanisms=dict(config=observed_config, hooks=observed_hooks),
                  team_repository_of_record_updated=False, retries_performed=0)
    write(receipts / '00-INTENT.json', intent)
    for name, row in rows.items():
        target = checkout / name
        target.parent.mkdir(parents=True, exist_ok=True)
        content = (capsule / 'payload' / name).read_bytes()
        require(len(content) == row['bytes'] and hashlib.sha256(content).hexdigest() == row['sha256'],
                'Capsule changed after initial validation')
        with target.open('xb') as stream:
            stream.write(content)
    git('add', '--', *sorted(rows))
    require(set(git('diff', '--cached', '--name-only', '-z').decode().split('\0')) - {''} == set(rows),
            'Staged names differ from exact whitelist')
    require(not git('diff', '--name-only', '-z'), 'Unstaged tracked changes')
    status = git('status', '--porcelain=v1', '--untracked-files=all', '-z').decode().split('\0')
    require({x[3:] for x in status if x} == set(rows) and all(x.startswith('A  ') for x in status if x),
            'Unexpected working-tree/index mutation')
    entries = {}
    for item in git('ls-files', '--stage', '-z', '--', *sorted(rows)).decode().split('\0'):
        if item:
            meta, name = item.split('\t', 1)
            mode, blob, stage = meta.split()
            require(mode == '100644' and stage == '0', 'Unexpected staged mode/stage')
            entries[name] = blob
    require(set(entries) == set(rows), 'Staged entry names differ')
    for name, row in rows.items():
        content = git('show', ':' + name)
        require(len(content) == row['bytes'] and hashlib.sha256(content).hexdigest() == row['sha256'],
                'Staged bytes differ: ' + name)
        require(git('hash-object', '--stdin', data=content).decode().strip() == entries[name],
                'Staged blob ID differs: ' + name)
    write(receipts / '01-STAGED.json', dict(exact_whitelist_and_bytes_verified=True, blobs=entries))
    git('commit', '-m', 'Add accepted PPO replay and matched-study reproduction sources')
    head = textgit('rev-parse', 'HEAD')
    require(textgit('rev-parse', 'HEAD^') == args.expected_parent, 'Commit parent differs')
    require(set(git('diff-tree', '--no-commit-id', '--name-only', '-r', '-z', head).decode().split('\0')) - {''}
            == set(rows), 'Committed names differ')
    require(not git('status', '--porcelain=v1', '--untracked-files=all'), 'Post-commit tree is not clean')
    for name, row in rows.items():
        content = git('show', head + ':' + name)
        require(len(content) == row['bytes'] and hashlib.sha256(content).hexdigest() == row['sha256'],
                'Committed bytes differ: ' + name)
        require(textgit('rev-parse', head + ':' + name) == entries[name], 'Committed blob differs')
    write(receipts / '02-COMMITTED.json', dict(commit=head, parent=args.expected_parent, blobs=entries))
    push = git('push', '--porcelain', 'origin', 'HEAD:refs/heads/' + BRANCH)
    remote = textgit('ls-remote', '--heads', 'origin', 'refs/heads/' + BRANCH)
    require(remote.split() == [head, 'refs/heads/' + BRANCH], 'Push outcome unconfirmed; do not retry blindly')
    require(not git('status', '--porcelain=v1', '--untracked-files=all'), 'Post-push tree is not clean')
    # Exact local commit blobs verified above; ls-remote binds that same Git object
    # to the remote branch. No self-referential Git binding enters the commit.
    binding = dict(schema='ppo-external-gitlab-binding014-v1', commit=head, parent=args.expected_parent,
                   branch=BRANCH, repository='https://gitlab.com/nvidia-harvard/jwst_inspect-autonomous',
                   source_manifest_sha256=d['source_manifest']['sha256'], bindings=d['bindings'],
                   publication_inputs_sha256=args.publication_inputs_sha256, exact_blobs=entries,
                   remote_ref_verified=True, working_tree_clean=True,
                   push_stdout=push.decode('utf-8', 'replace'),
                   team_repository_of_record='https://gitlab.com/gwen-sarapata/jwst_inspect-autonomous',
                   team_repository_of_record_updated=False, no_main_merge_or_force_push=True,
                   utc=datetime.now(timezone.utc).isoformat())
    write(receipts / 'GITLAB-BINDING-014.json', binding)
    print(json.dumps(dict(commit=head, remote_ref_verified=True,
                          binding_sha256=sha(receipts / 'GITLAB-BINDING-014.json'))))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, AssertionError, OSError, KeyError, subprocess.TimeoutExpired) as error:
        raise SystemExit('REFUSED OR INTERRUPTED; preserve checkout/receipts and inspect before resuming: ' + str(error))
