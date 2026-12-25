# MujoLab Release & Directory Layout Contract

This document defines the directory ownership lifecycle, version release workflow, and macOS single-bundle deployment rules for MujoLab.

## 1. Directory Lifecycle Contract

| Category | Paths | Lifecycle & Ownership |
| --- | --- | --- |
| **Git-tracked Source** | `studio/`, `frontend/src/`, `rl_lab/` scripts, `app/`, `scripts/`, `models/builtin/`, `policies/`, `tests/`, `docs/` | Canonical source tree tracked in Git. Always modified via commits and PRs. |
| **On-Demand External Assets** | `models/*` meshes (outside `models/builtin/`), `generated/` | Downloaded or compiled locally on demand via `mujolab fetch` or the in-app asset manager; safe to re-fetch or rebuild. |
| **Ephemeral Runtime & Scratch** | `logs/`, `work/` | Runtime artifacts only. `logs/desktop_app.log` auto-rotates (`RotatingFileHandler`, 2 MiB max × 3 backups). `work/` scratch files can be cleared via the App or CLI at any time. |
| **User Persistent Outputs** | `exports/` (1080p MP4 renders & exported bundles) | User deliverables. Never auto-deleted by builds, updates, or cleanup commands. |

## 2. Single-Source Version & Release Workflow

`VERSION` at the repository root is the single source of truth for the release version (read by `studio/core/version.py`, `frontend`, `pyproject.toml`, and `scripts/build_app.py`).

1. Bump the version across all tracked manifests:
   ```bash
   ./.venv/bin/python scripts/bump_version.py X.Y.Z
   ```
2. Rebuild the production frontend bundle:
   ```bash
   npm --prefix frontend run build
   ```
3. Commit, tag, and push the release:
   ```bash
   git commit -am "release: vX.Y.Z"
   git tag vX.Y.Z
   git push && git push --tags
   ```
4. Publish the GitHub Release for `vX.Y.Z`. Running instances automatically detect new releases via `/api/system/update/check`.
5. Refresh the single canonical macOS desktop bundle:
   ```bash
   ./.venv/bin/python scripts/build_app.py --install
   ```

## 3. macOS Single-Canonical-App & Launcher Persistence

- **Single installed bundle**: `scripts/build_app.py --install` compiles `app/app_launcher.c` into a universal Mach-O binary, dynamically discovers a stable Keychain signing identity (`Developer ID Application` > `Apple Development` > other valid cert > ad-hoc `-` fallback), anchors a TeamID-based Designated Requirement (no bare `cdhash`), verifies (`codesign --verify --deep --strict`), and syncs `Contents/` inside `/Applications/MujoLab.app` in-place (preserving the `.app` root inode and macOS TCC grants; falls back to `~/Applications/MujoLab.app` only if `/Applications` is not writable).
- **Runtime log & PID location**: On macOS, the native launcher and `app/desktop_app.py` write `desktop_app.log` and `desktop_app.pid` under `~/Library/Logs/MujoLab` (overridable via `MUJOLAB_LOG_DIR`) instead of writing runtime logs/PIDs into the repository folder (which may live under `~/Desktop`).
- **Project-root pointer**: `--install` writes the absolute repository path to `~/.config/mujolab/project_root` (mode `0644`), so `/Applications/MujoLab.app` always launches this checkout without keeping a duplicate `.app` inside the repository folder.
- **LaunchServices & Spotlight hygiene**: `--install` enables `--clean-legacy` by default, unregistering (`lsregister -u`) and deleting legacy/duplicate bundles (such as `Robotera 仿真实验室.app` or stale `MujoLab.app` copies inside the repo), then registering only the installed `/Applications/MujoLab.app` via `lsregister -f`.
- **Native launcher lookup order** (`app/app_launcher.c`):
  1. `MUJOLAB_PROJECT_ROOT` (or legacy `ROBOTERA_PROJECT_ROOT`) environment variable
  2. `~/.config/mujolab/project_root` saved pointer
  3. Bundle ancestor directories (up to 4 levels)
  4. `$HOME/MujoLab` and `$HOME/mujolab` standard clone locations
