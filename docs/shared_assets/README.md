# Shared Assets Custody

Source of record for the layout of `/data/shared/assets`, its publisher, and the workstation launchers kept beside it. The administrator installs the live copies from these files; nothing deploys on merge, so a change to a live copy lands here in the same request.

## Contents

- [1. Files And Their Live Paths](#1-files-and-their-live-paths)
- [2. Changing A Live Copy](#2-changing-a-live-copy)
- [3. The 2026-09-27 Migration](#3-the-2026-09-27-migration)

## 1. Files And Their Live Paths

- **`bin/jwst-asset-publish`:** `/usr/local/bin/jwst-asset-publish`, the publisher, its layout rules and its reproducibility gate.
- **`docs/shared_assets/assets_README.md`:** `/data/shared/assets/README.md`, the member-facing rules; the publisher fills the block between the generated-index markers.
- **`docs/shared_assets/workstation_README.md`, `docs/shared_assets/quarantine_README.md`:** the `README.md` in `/data/shared/assets/_workstation/` and `/data/shared/assets/_quarantine/`.
- **`assets/desktop/`, `assets/desktop-admin/`, `assets/icons/`:** `/data/shared/assets/_workstation/desktop/`, `desktop-admin/` and `icons/`. The `jwst-seat-flight-*` launchers in `assets/desktop/` are not deployed.
- **`bin/jwst-install-launchers`:** `/usr/local/sbin/jwst-install-launchers`, which copies the launcher folders onto every roster member's Desktop and application menu.
- **`docs/shared_assets/migration_20260927.json`, `docs/shared_assets/repoint_workstation_paths.py`:** the plan and the path rewrite of the one-time move into the deliverable layout.

## 2. Changing A Live Copy

- **Branch first:** change the file here on a topic branch and open the request before or with the live change, so the next merge carries it instead of reverting it.
- **Publisher:** exercise it against a sandbox root (`JWST_ASSET_ROOT`, `JWST_ASSET_SPOOL`, and `GITTEMU_AUDIT_TOOL` pointed at a missing file so no test reaches the audit log), then `sudo install -o root -g root -m 0755 bin/jwst-asset-publish /usr/local/bin/`.
- **Rules:** `sudo install -o root -g jwst -m 0444 docs/shared_assets/assets_README.md /data/shared/assets/README.md`, then `sudo jwst-asset-publish index` to refill the current-asset list.
- **Launchers:** `sudo install -o root -g jwst -m 0644 assets/desktop/<name>.desktop /data/shared/assets/_workstation/desktop/` (or `desktop-admin/`), then `sudo jwst-install-launchers`.
- **Confirm:** `jwst-asset-publish check` reports the tree against the rules.

## 3. The 2026-09-27 Migration

49 published versions were moved by rename into 21 deliverables with every byte kept, and 16 old flat paths kept a read-only alias because a current publication or a team's canonical `main` still resolves them. `/data/shared/assets/LEGACY_PATHS.csv` maps every old path to its new location. Decisions D-apmc5-146 to D-apmc5-149 in the Digital Twin decision log record the layout, the gate, the agent-standard sections 69 to 74 and the workstation permissions; the session log is `/data/shared/agent_logs/2026-09-27T094029-0700__apmc5__cursor__shared-assets-layout-and-retirement.md`.
