# Historical experiment storage and recovery

The working project now occupies approximately **34.03 GB**, down from **150.49 GB** of resident file data. **116.46 GB** was reclaimed by archiving 13,400 historical files. Windows compression and hard links are accounted for in the project scan.

The scientific results, current report/video, scene assets, accepted corrected-study inputs and loose model checkpoints remain local. All 4,780 explicitly protected working files passed a post-cleanup hash comparison. Historical scripts may require their raw data restored before rerunning.

Files are retained on `jwst-ws` in the owner's private project storage. The catalog records each exact remote location, original relative path, size and SHA-256. Newly created bundles are under `/data/scratch2/<member>/capstone-local-archive-20261020`. Existing verified files remain at their recorded locations; do not remove those server files without migrating this catalog.

The server README section 18 states scratch overflow storage is not deleted by age and gives a 500 GB personal limit. This is project-server retention, not an independent disaster-recovery backup. No new storage service or GPU capacity was purchased.

## Restore

Download `restore_archived_project.py` and `RECOVERY-CATALOG.jsonl.gz` from this folder. Python 3.10+ and the existing private SSH connection for `ccoffrant@jwst-ws` are required. The default private key location is `~/.ssh/jwst_christiancoffrant`.

List relevant paths and their total size first:

```powershell
python restore_archived_project.py --catalog RECOVERY-CATALOG.jsonl.gz --contains "RUN-FOLDER-NAME/"
```

Restore one exact path printed by that listing:

```powershell
python restore_archived_project.py --catalog RECOVERY-CATALOG.jsonl.gz --path "ORIGINAL/RELATIVE/PATH" --restore --destination "C:/path/to/recovery"
```

To restore to the original locations, use `--in-place --workspace-root "C:/Users/chris/OneDrive/Documents/Harvard Capstone"` instead of `--destination`. Existing files are never overwritten. Every restored file is checked against its recorded size and SHA-256. Remote extraction uses a CPU-only scheduler job and no GPU.

## Verification

All new archive members were checked against the original local hashes before deletion. Existing remote copies were independently hashed. Full-file restoration was tested through the helper for both recovery types. `RESULT.json` records the completed cleanup; the compressed catalog contains the actual removed paths. Source code and scientific outputs were not recomputed or revised.
