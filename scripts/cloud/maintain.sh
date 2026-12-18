#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
root=$PWD
py=$root/desk/.venv/bin/python
cli=$root/desk/.venv/bin/openai-tradingagents
mkdir -p desk/.tools/home research/{history,watchlists,backtests,reports,accuracy,strategies,risk}
touch desk/KILL
export UV_CACHE_DIR="$root/desk/.tools/cache/uv"
for dir in desk/.venv desk/.tools/{aihf,vibe}; do
    uv pip check --python "$dir/bin/python"
done
# No inherited credentials, user configs or desk/.env in the check directory.
scratch=$(mktemp -d "$root/desk/.tools/check.XXXXXXXX")
clean() {
    env -i PATH="$PATH" HOME="$root/desk/.tools/home" LANG=C.UTF-8 \
        OPENAI_AGENTS_DISABLE_TRACING=1 OTA_ENABLE_LIVE=no "$@"
}
clean "$py" scripts/check_repo.py
clean "$py" scripts/cloud/committee.py
clean "$py" -m pytest -q scripts/cloud/test_research.py
clean "$py" -c 'import pandas, numpy, matplotlib, yfinance'
clean desk/.tools/aihf/bin/python -c 'from importlib.metadata import version; print("aihf", version("aihf"))'
clean desk/.tools/aihf/bin/aihf backtest --help >/dev/null
clean desk/.tools/vibe/bin/vibe-trading --version
clean desk/.tools/ta/node_modules/.bin/tradingagents --version
(
    cd "$scratch"
    clean "$py" -m pytest -q "$root/desk/tests"
    ln -s "$root/desk/KILL" KILL
    clean "$cli" doctor
    for symbol in NVDA MU AAPL; do
        clean "$cli" "$symbol" --dry-run --only brain,vibe,committee,aihf --out "$root/research/reports" >"$root/research/history/$symbol.log"
        grep -Fx 'Verdict: NO-GO' "$root/research/history/$symbol.log"
    done
)
for file in code/strategies/*.py; do
    echo "Synthetic: $file"
    clean "$py" "$file" --synthetic >"research/backtests/$(basename "$file").txt"
done
