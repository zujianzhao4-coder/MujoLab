#!/usr/bin/env sh
# MujoLab one-line installer for macOS & Linux (POSIX sh compatible)
#
# Usage:
#   ./install.sh [--full] [--fetch-models] [--mirror tsinghua|aliyun|ustc|pypi] [--no-uv] [--install-uv] [--dry-run]

set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$SCRIPT_DIR"

PROFILE="core"
FETCH_MODELS=0
MIRROR=""
NO_UV=0
INSTALL_UV=0
DRY_RUN=0

usage() {
    cat <<'EOF'
MujoLab installer (macOS / Linux)

Usage:
  ./install.sh [options]

Options:
  --core              Install lightweight core (~60 MB, default)
  --full              Install full vision + desktop stack (requirements.txt)
  --fetch-models      Also download Robotera & MuJoCo Menagerie robot models
  --mirror <name>     PyPI mirror preset: pypi | tsinghua | aliyun | ustc
  --install-uv        Install uv automatically if missing (10-15s setup)
  --no-uv             Disable uv and fall back to python3 -m venv + pip
  --dry-run           Print planned commands without modifying .venv
  -h, --help          Show this help message
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --core)
            PROFILE="core"
            ;;
        --full)
            PROFILE="full"
            ;;
        --fetch-models)
            FETCH_MODELS=1
            ;;
        --mirror)
            shift
            [ "$#" -gt 0 ] || { echo "[error] --mirror requires a value" >&2; exit 2; }
            MIRROR="$1"
            ;;
        --mirror=*)
            MIRROR="${1#--mirror=}"
            ;;
        --no-uv)
            NO_UV=1
            ;;
        --install-uv)
            INSTALL_UV=1
            ;;
        --dry-run)
            DRY_RUN=1
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[error] Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

find_uv() {
    if command -v uv >/dev/null 2>&1; then
        command -v uv
        return 0
    fi
    if [ -x "$HOME/.local/bin/uv" ]; then
        printf '%s\n' "$HOME/.local/bin/uv"
        return 0
    fi
    if [ -x "$HOME/.cargo/bin/uv" ]; then
        printf '%s\n' "$HOME/.cargo/bin/uv"
        return 0
    fi
    return 1
}

UV_BIN=""
if [ "$NO_UV" -eq 0 ]; then
    if UV_BIN="$(find_uv 2>/dev/null)"; then
        echo "[install] Detected uv: $UV_BIN"
    elif [ "$INSTALL_UV" -eq 1 ] && command -v curl >/dev/null 2>&1; then
        echo "[install] Installing uv..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
        export PATH
        UV_BIN="$(find_uv 2>/dev/null || true)"
    elif [ -t 0 ] && [ "$DRY_RUN" -eq 0 ] && command -v curl >/dev/null 2>&1; then
        printf "[install] uv is not installed. Install lightweight uv for ~15s setup? [y/N] "
        read -r reply || reply=""
        case "$reply" in
            y|Y|yes|YES)
                curl -LsSf https://astral.sh/uv/install.sh | sh
                PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
                export PATH
                UV_BIN="$(find_uv 2>/dev/null || true)"
                ;;
            *)
                echo "[install] Continuing with standard python3 -m venv + pip..."
                ;;
        esac
    fi
fi

PY_BIN=""
for cand in python3.12 python3 python; do
    if command -v "$cand" >/dev/null 2>&1; then
        PY_BIN="$(command -v "$cand")"
        break
    fi
done

set -- scripts/bootstrap.py --install --profile "$PROFILE"
if [ -n "$MIRROR" ]; then
    set -- "$@" --mirror "$MIRROR"
fi
if [ "$FETCH_MODELS" -eq 1 ]; then
    set -- "$@" --fetch-models
fi
if [ "$NO_UV" -eq 1 ]; then
    set -- "$@" --no-uv
fi
if [ "$DRY_RUN" -eq 1 ]; then
    set -- "$@" --dry-run
fi

if [ -n "$PY_BIN" ]; then
    "$PY_BIN" "$@"
elif [ -n "$UV_BIN" ]; then
    "$UV_BIN" run --python 3.12 python "$@"
else
    echo "[error] Neither python3 nor uv was found. Install Python 3.12+ or re-run with --install-uv." >&2
    exit 1
fi

echo ""
echo "MujoLab setup complete!"
echo "  Start 3D Studio : ./.venv/bin/mujolab"
echo "  Open in browser : ./.venv/bin/mujolab --open"
echo "  Check env       : ./.venv/bin/mujolab check"
echo "  Fetch all robots: ./.venv/bin/mujolab fetch --download --prepare"
