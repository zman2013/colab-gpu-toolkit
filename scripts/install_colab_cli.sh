#!/usr/bin/env bash
set -euo pipefail

if command -v uv >/dev/null 2>&1; then
    uv_bin=$(command -v uv)
else
    uv_bin="${HOME}/.local/bin/uv"
fi

if [[ ! -x "$uv_bin" ]]; then
    curl -fsSL https://astral.sh/uv/install.sh | sh
fi

"$uv_bin" python install 3.13
"$uv_bin" tool install --python 3.13 --with keyrings.alt --with pysocks "google-colab-cli==0.8.0"
printf 'Authorize with: %s/colab sessions\n' "$("$uv_bin" tool dir --bin)"
