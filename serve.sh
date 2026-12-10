#!/usr/bin/env bash
# Launch Qwen4-35B-A3B on 1x RTX 3090 24 GB: 6 lanes x 128K ctx, 100% GPU-resident experts.
set -euo pipefail

STRATA_HOME="${STRATA_HOME:-$HOME/strata-qwen4}"
MODELS_DIR="${MODELS_DIR:-$STRATA_HOME/models}"
BIN_DIR="${BIN_DIR:-$STRATA_HOME/bin-sm86-w64}"
CTRL_DIR="${CTRL_DIR:-$STRATA_HOME/src/Strata/terminal}"
PYBIN="${PYBIN:-python3}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-18038}"
MAX_CTX="${MAX_CTX:-131072}"          # 128K per lane (set 65536 for 6x64K)
BATCH="${BATCH:-6}"                   # 6 concurrent lanes = 786K total slot ctx
KV_RESIDENT="${KV_RESIDENT:-8192}"    # 8K hot KV/lane in VRAM; full 128K streamed from pinned RAM
CONV_CACHE_MIB="${CONV_CACHE_MIB:-4096}"
BATCH_DF2="${BATCH_DF2:-0}"           # DFlash2 on solo (c=1), off during multi-lane batching
EFFORT="${EFFORT:-off}"               # off | low | medium | high
TIER2_FAST="${TIER2_FAST:-1}"         # 1 = PR #8948 33 speed switches; 0 = bit-exact defaults

TRUNK_GGUF="${TRUNK_GGUF:-$MODELS_DIR/trunk40-UD-IQ4_XS.gguf}"
PACK_DIR="${PACK_DIR:-$MODELS_DIR/pack}"
PLE_GGUF="${PLE_GGUF:-$MODELS_DIR/Qwen4-35B-A3B-engram-Q8_0.gguf_file}"
EXPERT_PROFILE="${EXPERT_PROFILE:-$MODELS_DIR/expert-profile-40x256.bin}"
DFLASH2_PACK="${DFLASH2_PACK:-$MODELS_DIR/dflash2-q4sel.pack}"
DRAFT_VOCAB="${DRAFT_VOCAB:-$MODELS_DIR/draft_vocab_en.bin}"
TOKENIZER_DIR="${TOKENIZER_DIR:-$PACK_DIR/tokenizer}"
CONFIG_PATH="${CONFIG_PATH:-$STRATA_HOME/active-config.json}"
LOG_PATH="${LOG_PATH:-$STRATA_HOME/engine.log}"

export LD_LIBRARY_PATH="$BIN_DIR:${LD_LIBRARY_PATH:-}"

"$PYBIN" - "$CONFIG_PATH" << PY
import json, os, sys

cfg_path = sys.argv[1]
batch = int("$BATCH")
kv_res = int("$KV_RESIDENT")
bdf2 = "$BATCH_DF2"
tier2 = "$TIER2_FAST"

args = [
    "--pack", "$PACK_DIR",
    "--native", "$TRUNK_GGUF",
    "--native-dense-gguf", "$TRUNK_GGUF",
    "--ple-gguf", "$PLE_GGUF",
    "--ple-io", "ram",
    "--expert-profile", "$EXPERT_PROFILE",
    "--expert-cache", "auto",
    "--prefill", "4096",
    "--vram-reserve-mib", "768" if batch > 1 else "512",
    "--max-context", "$MAX_CTX",
    "--kv", "int8",
    "--prompt-cache", "6",
    "--prompt-cache-every", "2048",
    "--prompt-cache-tail",
    "--conversation-cache-mib", "$CONV_CACHE_MIB",
    "--draft", "dflash2",
    "--draft-model", "$DFLASH2_PACK",
    "--draft-fallback", "none",
    "--draft-tap", "block-input",
    "--spec", "8",
    "--draft-conf", "0.35",
    "--suffix-draft", "3",
    "--lookup-max-t", "64",
    "--mtp-draft-vocab", "$DRAFT_VOCAB",
]
if kv_res > 0:
    args += ["--kv-resident", str(kv_res)]
elif batch <= 1:
    args += ["--kv-grow"]
if batch > 1:
    args += ["--batch", str(batch)]

env = {}
if tier2 == "1":
    env["STRATA_TIER2_FAST"] = "1"
if batch > 1:
    env["STRATA_BATCH_DF2"] = bdf2

cfg = {
    "exe": "$BIN_DIR/strata",
    "args": args,
    "cwd": "$CTRL_DIR",
    "tokenizer": "$TOKENIZER_DIR",
    "model_name": "qwen4-35b-a3b-ud-iq4_xs",
    "arch": "qwen4exp_q4_lite",
    "backend": "cuda",
    "drafting": "manual",
    "parallel": batch,
    "host": "$HOST",
    "port": int("$PORT"),
    "lib_dirs": ["$BIN_DIR"],
    "env": env,
    "effort": "$EFFORT",
    "log": "$LOG_PATH",
}
with open(cfg_path, "w") as f:
    json.dump(cfg, f, indent=2)
PY

cd "$CTRL_DIR"
exec "$PYBIN" -m serve.server \
  --engine strata \
  --config "$CONFIG_PATH" \
  --host "$HOST" \
  --port "$PORT" \
  --no-api-key
