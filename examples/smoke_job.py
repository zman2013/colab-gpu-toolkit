"""Report the remote GPU and write a small artifact for transfer verification."""

import json
import subprocess
from pathlib import Path

gpu = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
    capture_output=True,
    check=True,
    text=True,
).stdout.strip()

path = Path("/content/colab-toolkit-smoke/result.json")
path.parent.mkdir(parents=True, exist_ok=True)
temporary = path.with_suffix(".tmp")
temporary.write_text(json.dumps({"gpu": gpu}) + "\n", encoding="utf-8")
temporary.replace(path)
print(f"GPU: {gpu}", flush=True)
