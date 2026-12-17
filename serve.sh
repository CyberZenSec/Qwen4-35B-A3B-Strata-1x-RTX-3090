#!/usr/bin/env bash
# Launch Qwen4-35B-A3B on 1x RTX 3090 24 GB: 6 lanes x 128K ctx (12K hot VRAM KV/lane),
# fixed-width batch DFlash2 (MAXX=3, CONF=0, 0 graph evictions), 100% GPU-resident experts + zero-doorbell (Strata v0.2.33 W64).
set -euo pipefail

STRATA_HOME="${STRATA_HOME:-$HOME/strata-qwen4}"
MODELS_DIR="${MODELS_DIR:-$STRATA_HOME/models}"
BIN_DIR="${BIN_DIR:-$STRATA_HOME/bin-sm86-w64}"
CTRL_DIR="${CTRL_DIR:-$STRATA_HOME/src/Strata/terminal}"
PYBIN="${PYBIN:-python3}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-18038}"
MAX_CTX="${MAX_CTX:-131072}"          # 128K per lane
BATCH="${BATCH:-6}"                   # 6 concurrent lanes = 786K total slot ctx (set BATCH=8 KV_RESIDENT=8192 for 8x128K)
KV_RESIDENT="${KV_RESIDENT:-12288}"   # 12K hot KV/lane in VRAM (1,733 MiB startup free VRAM on v0.2.33 + 100% zero-doorbell graph; 97.4% VRAM hit at 19.3K)
CONV_CACHE_MIB="${CONV_CACHE_MIB:-4096}"
BATCH_DF2="${BATCH_DF2:-1}"           # 1 = fixed-width batch DFlash2 (up to 428 tok/s @ c=6, 0 graph evictions); 0 = solo-only DFlash2
BATCH_WIDE_DF2="${BATCH_WIDE_DF2:-1}" # Required on sm_86 with --spec 8 when BATCH_DF2=1 (win_cap=64)
BATCH_DF2_CONF="${BATCH_DF2_CONF:-0}" # 0 = fixed draft width across active slots (eliminates CUDA graph eviction thrashing)
BATCH_DF2_MAXX="${BATCH_DF2_MAXX:-3}" # 3 drafts/slot/window (sweet spot on 3090; 0 graph evictions, 55-60% BDONE acceptance)
BATCH_SUFFIX="${BATCH_SUFFIX:-0}"     # 0 = disable variable-width batch suffix drafts to keep graph shapes bounded
DF2_MAX_ACTIVE="${DF2_MAX_ACTIVE:-0}" # 0 = draft on all active slots; set >0 (e.g. 4) to auto-backoff above N active slots
EFFORT="${EFFORT:-off}"               # off | low | medium | high
RTX30_EXACT="${RTX30_EXACT:-1}"       # 1 = v0.2.33 STRATA_RTX30_Q4_EXACT=1 (+514 MiB free VRAM via LAZY + SLOT_SLIM) w/ uncapped c=6 DF2
RTX30_FAST="${RTX30_FAST:-0}"         # 1 = opt-in v0.2.33 STRATA_RTX30_Q4=1 fast mode (16/16 probe clean, +15.9% solo JSON)
PR9141_TUNED="${PR9141_TUNED:-1}"     # 1 = v0.2.32+ (#9141) VRAM reclamation + serving stack (P2=3 kept OFF)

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
pr9141_tuned = "$PR9141_TUNED"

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
    "--prompt-cache", str(batch),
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
if "$RTX30_FAST" == "1":
    # Strata v0.2.33 opt-in RTX 30 fast mode (+514 MiB startup VRAM, +15.9% solo JSON).
    # Uncap DF2_CAP & SERVE_FAIR so c=5..6 retain full fixed-width MAXX=3 batch DFlash2.
    env.update({
        "STRATA_RTX30_Q4": "1",
        "STRATA_RTX30_Q4_DF2_CAP": "0",
        "STRATA_RTX30_Q4_SERVE_FAIR": "0",
    })
elif "$RTX30_EXACT" == "1":
    # Strata v0.2.33 bit-exact RTX 30 mode (+514 MiB startup / +624 MiB end-of-sweep VRAM via
    # CUDA_MODULE_LOADING=LAZY + STRATA_SLOT_SLIM=1) while keeping c=5..6 DFlash2 uncapped.
    env.update({
        "STRATA_RTX30_Q4_EXACT": "1",
        "STRATA_RTX30_Q4_DF2_CAP": "0",
        "STRATA_RTX30_Q4_SERVE_FAIR": "0",
    })
if pr9141_tuned == "1":
    # Strata v0.2.32 (#9141) VRAM reclamation (+630..846 MiB free) + serving & sm_86 fast paths.
    # STRATA_PROMPT_ATTN_P2=3 stays OFF to avoid 8-bit softmax clipping on sharp tool prompts (#8948).
    env.update({
        "STRATA_NATIVE_DENSE_ARENA": "1",
        "STRATA_CUDA_STACK_BYTES": "256",
        "STRATA_SHARED_KV_POOL": "1",
        "STRATA_PREFIX_COW": "1",
        "STRATA_GDN_W64_PIPE": "1",
        "STRATA_DF2_OVERLAP_CTX": "1",
        "STRATA_DF2_KV_FUSE": "1",
        "STRATA_IQ3_SH9": "1",
        "STRATA_ROUTER_FUSED": "1",
        "STRATA_KV_STREAM_FAST": "1",
        "STRATA_KV_HOST_LAZY": "1",
        "STRATA_PF_R16": "1",
        "STRATA_PF_DM16": "1",
        "STRATA_GDN_TC_NP": "1",
        "STRATA_DENSE_I8_TC_MIN_T": "8",
        "STRATA_DENSE_I8_TC_Q8_ONLY": "1",
        "STRATA_VERIFY_DEVICE_HITS": "1",
    })
if batch > 1:
    env["STRATA_BATCH_DF2"] = bdf2
    if bdf2 != "0":
        env["STRATA_BATCH_WIDE_DF2"] = "$BATCH_WIDE_DF2"
        env["STRATA_BATCH_DF2_CONF"] = "$BATCH_DF2_CONF"
        env["STRATA_BATCH_DF2_MAXX"] = "$BATCH_DF2_MAXX"
        env["STRATA_BATCH_SUFFIX"] = "$BATCH_SUFFIX"
        if int("$DF2_MAX_ACTIVE") > 0:
            env["STRATA_DF2_MAX_ACTIVE_SLOTS"] = "$DF2_MAX_ACTIVE"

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
