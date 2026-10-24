#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROLE="${1:-analysis}"
case "$ROLE" in analysis|rfdetr|rfdetr-analysis) ;; *) echo "Expected analysis, rfdetr, or rfdetr-analysis" >&2; exit 2 ;; esac
UV="${UV_BIN:-uv}"
ENV_DIR="$ROOT/.venvs/$ROLE"
LOCK_DIR="$ROOT/environments/$ROLE"
if [[ "$ROLE" == analysis && "$(uname -s)" == Darwin ]]; then
    LOCK_DIR="$ROOT/environments/analysis-macos"
fi
if [[ ! -f "$ENV_DIR/pyvenv.cfg" ]]; then
    "$UV" venv --python 3.10 "$ENV_DIR"
fi
# Existing macOS analysis also reuses the root's plotting packages.
if [[ "$ROLE" == analysis && "$(uname -s)" == Darwin && -x "$ROOT/.venv/bin/python" ]]; then
    "$ENV_DIR/bin/python" - "$ROOT/.venv" <<'PY'
from pathlib import Path
import subprocess, sys, sysconfig
base = Path(sys.argv[1])
site = subprocess.check_output([str(base/'bin/python'), '-c', 'import sysconfig; print(sysconfig.get_path("purelib"))'], text=True).strip()
(Path(sysconfig.get_path('purelib'))/'ego_base_environment.pth').write_text(site+'\n')
PY
fi
if [[ "$ROLE" == rfdetr || "$ROLE" == rfdetr-analysis ]]; then
    BASE="$ROOT/.venv"
    if [[ "$ROLE" == rfdetr-analysis ]]; then BASE="$ROOT/.venvs/rfdetr"; fi
    [[ -x "$BASE/bin/python" ]] || { echo "Prepare the base environment first: $BASE" >&2; exit 2; }
    "$ENV_DIR/bin/python" - "$BASE" <<'PY'
from pathlib import Path
import subprocess, sys, sysconfig
base = Path(sys.argv[1])
site = subprocess.check_output([str(base/'bin/python'), '-c', 'import sysconfig; print(sysconfig.get_path("purelib"))'], text=True).strip()
(Path(sysconfig.get_path('purelib'))/'ego_base_environment.pth').write_text(site+'\n')
PY
    "$UV" pip install --python "$ENV_DIR/bin/python" --no-deps -r "$LOCK_DIR/overlay.lock"
else
    "$UV" pip install --python "$ENV_DIR/bin/python" --no-deps -r "$LOCK_DIR/requirements.lock"
fi
"$ENV_DIR/bin/python" - "$LOCK_DIR/requirements.lock" <<'PY'
import importlib.metadata as metadata
from pathlib import Path
import sys
errors = []
for line in Path(sys.argv[1]).read_text().splitlines():
    if not line or line.startswith('#'): continue
    name, expected = line.split('==', 1)
    try: actual = metadata.version(name)
    except metadata.PackageNotFoundError: actual = 'missing'
    if actual != expected: errors.append(f'{name}: expected {expected}, got {actual}')
if errors: raise SystemExit('\n'.join(errors))
print('Frozen runtime versions verified')
PY
echo "Ready: $ENV_DIR/bin/python"
