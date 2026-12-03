#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export TOKENIZER_DIR="${TOKENIZER_DIR:-$PRETRAINED_MODEL_PATH/tokenizer}"
export WSP_AUTO_DOWNLOAD=false
export WSP_INITIALIZATION="${WSP_INITIALIZATION:-checkpoint_overlay}"
export WSP_MODE=auto
PY="${WSP_PYTHON:-${CONDA_ENV:-${CONDA_PREFIX:-}}/bin/python}"
if [[ "$PY" == /bin/python ]]; then PY=python; fi
QWEN_FEATURE_ID="$("$PY" - "$QWEN_FEATURE_CACHE" <<'PYTHON'
import json
import sys
from pathlib import Path

manifest = json.loads((Path(sys.argv[1]) / "manifest.json").read_text())
print(manifest["assets_identity"])
PYTHON
)"
export QWEN_FEATURE_ID
source "$ROOT/recipes/common/launcher_common.sh"
wsp_distributed_train_launch "$ROOT" "$ROOT/configs/posttrain/robodojo_joint_t5_vlm.yaml" "$@"
