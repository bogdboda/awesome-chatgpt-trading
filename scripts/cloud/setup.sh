#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
mkdir -p desk/.tools/{home,ta}
touch desk/KILL
export UV_CACHE_DIR="$PWD/desk/.tools/cache/uv" npm_config_cache="$PWD/desk/.tools/cache/npm"
node -e 'if (+process.versions.node.split(".")[0] < 20) process.exit(1)'
install_env() {
    local dir=$1 lock=$2
    if [[ ! -x $dir/bin/python ]]; then
        uv venv --python 3.12 "$dir"
    fi
    "$dir/bin/python" -c 'import sys; assert sys.version_info[:2] == (3,12)'
    uv pip sync --link-mode copy --python "$dir/bin/python" "scripts/cloud/$lock.txt"
    uv pip check --python "$dir/bin/python"
}
install_env desk/.venv core
install_env desk/.tools/vibe vibe
install_env desk/.tools/aihf aihf
desk/.tools/aihf/bin/python desk/tools/patch_aihf_models.py gpt-6.3-astra
cp scripts/cloud/package*.json desk/.tools/ta/
npm ci --prefix desk/.tools/ta --ignore-scripts --no-audit --no-fund
bash scripts/cloud/maintain.sh
