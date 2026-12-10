# Qwen4-35B-A3B on 1× RTX 3090 24 GB — 6 Lanes × 128K Context (Strata v0.1.78 + PR #8948)

Reproducible recipe for serving **Qwen4-35B-A3B (`UD-IQ4_XS`)** at **6 concurrent lanes × 128K context (`786K` total slot context)** on a **single NVIDIA RTX 3090 24 GB (`sm_86`)** while keeping **100% of MoE experts (`10,240 / 10,240`) resident in VRAM** with zero evictions.

## Verified Results (`1× RTX 3090 24 GB`, `sm_86`, CUDA `12.8.93`, GCC `13.3.0`)

Engine: **`Strata v0.1.78` + PR `#8948` (`04b40e2ad`, `W64` + `STRATA_TIER2_FAST=1`, 33 switches)**  
Quants: **`UD-IQ4_XS`** trunk (100% GPU) · **`Q8_0`** Engram/PLE (RAM-locked) · **`int8`** KV (`--kv-resident 8192` + streamed host KV) · **`DFlash2 Q4_0` + `Q4_0` selector** (`213 MiB`) + **`W64` suffix draft**

### 128K Context & Concurrency
| Workload / Config | Throughput | Resident Experts | VRAM Free (idle → post-bench) | Notes |
|---|---:|---:|---:|---|
| **`6` lanes × `128K` (`--kv-resident 8192`)** *(sweet spot)* | **`411.5 tok/s` agg @ `c=6`** (`68.6/stream`) | **`10,240 / 10,240` (100%)** | **`1,121` → `961 MiB`** | `786K` total slots, `7.74 GiB` pinned RAM |
| **`122K` Prefill + Mid-Haystack Needle (`121,880` tok)** | **`6,496.8 tok/s`** (`18.76s`) | **`10,240 / 10,240` (100%)** | `3,215 MiB` (solo) | Needle `ORION-9173402` **PASS** |
| **Decode AT `122K` KV depth (`--kv-resident 8192`)** | **`218.7 tok/s`** (`2.27 tok/rd`) | **`10,240 / 10,240` (100%)** | `3,215 MiB` (solo) | Beats `--kv-grow` (`206.1 tok/s`, `9,598/10,240` experts) |
| `6` lanes × `64K` (`--kv-resident 8192`) | **`355.2 tok/s` @ `c=4` · `428.2 tok/s` @ `c=6`** | **`10,240 / 10,240` (100%)** | `1,811` → `1,577 MiB` | Extra VRAM headroom if 64K/lane is enough |
| `8` lanes × `128K` (`--kv-resident 8192`) | `375.8 tok/s` agg @ `c=8` (`47.0/stream`) | `10,026 / 10,240` (97.9%) | `769` → `459 MiB` | Evicts 214 experts → slower than `6 × 128K` |
| `2` lanes × `128K` (VRAM-only KV, no streaming) | `189.7 tok/s` agg @ `c=2` (`94.9/stream`) | `9,031 / 10,240` (88.2%) | `773` → `625 MiB` | Lending 3.09 GiB VRAM to KV hurts throughput |

### Solo (`c=1`) Decode & `17.3K` Prefill (`n=3` interleaved medians)
| Workload | `#8948` Default-ON (bit-exact vs `main`) | `#8948` `STRATA_TIER2_FAST=1` | Notes |
|---|---:|---:|---|
| **Hard Prose** (`256` tok) | `283.1 tok/s` (`2.48 tok/rd`) | **`289.9 tok/s`** (`2.59 tok/rd`) | Greedy deterministic |
| **Strict JSON** (`256` tok) | `321.3 tok/s` (`3.42 tok/rd`) | **`335.3 tok/s`** (`3.38 tok/rd`) | 8K JSON schema: `1.41s` cold / `0.27s` warm |
| **Code** (`400` tok) | `348.3 tok/s` (`3.88 tok/rd`) | **`372.7 tok/s`** (`4.05 tok/rd`) | `#8860` T2 peaked at **`377.5 tok/s`** (`4.18 tok/rd`) |
| **W64 Code Edit** (`384` tok) | **`450.2 tok/s`** (`6.38 tok/rd`) | `425.2 tok/s` (`4.86 tok/rd`) | `--suffix-draft 3 --lookup-max-t 64` |
| **`17.3K` Prefill + Needle** | `5,825.7 e2e / 6,096.8 kern` | **`6,492.9 e2e / 6,829.9 kern`** | `#8860` T2: **`6,569.3 / 6,914.6 tok/s`**, needle **PASS** |

---

## Why 6 Lanes × 128K Fits at 100% GPU Experts (The Key Tricks)

Four choices make `6 × 128K` work on 24 GB VRAM without evicting a single expert:

1. **Streamed `int8` KV (`--kv int8 --kv-resident 8192`) + `#8948`'s `STRATA_KV_STREAM_FAST=1` & `STRATA_KV_HOST_LAZY=1`:**
   - Holding `128K` `int8` KV in VRAM costs **`1.55 GiB` per slot** — even 2 lanes steal `3.09 GiB` from the expert cache (`9,031/10,240` experts → `189.7 tok/s` @ `c=2`).
   - Pinning only the hot `8,192` tokens per lane in VRAM (`0.34 GiB`/slot, `2.03 GiB` total for 6 lanes) and lazily pinning the full `128K` (`1.29 GiB`/slot, `7.74 GiB` total) in host RAM keeps **all `10,240 / 10,240` experts on GPU**.
   - Even at `122K` filled context depth, streamed KV (`218.7 tok/s`) **beats** full-VRAM `--kv-grow` (`206.1 tok/s`) because avoiding 642 expert evictions saves far more latency than PCIe Gen4 KV streaming costs.
2. **Compact `Q4_0` DFlash2 + `Q4_0` Selector (`dflash2-q4sel.pack`, `213 MiB`) + `--draft-fallback none`:**
   - Frees ~700 MiB vs MTP-4 + BF16 selector (~`294 MiB` total drafter VRAM including 40.5K draft head & ring), with `--draft-tap block-input --spec 8 --draft-conf 0.35`.
3. **Disable per-slot DFlash2 during multi-lane batching (`STRATA_BATCH_DF2=0`):**
   - Solo (`c=1`) requests automatically get full DFlash2 + Wide-64 (`360–450 tok/s`).
   - Multi-lane (`c=2..6`) requests skip duplicating drafter state across slots, saving VRAM and keeping `c=6` aggregate throughput above `410 tok/s`.
4. **RAM-locked `Q8_0` Engram/PLE (`--ple-io ram` + `LimitMEMLOCK=infinity`) & Text-Only (`0 MiB` vision):**
   - Keeps the `20.3 GiB` PLE table locked in host RAM with zero VRAM footprint and avoids page-reclaim stalls (measured up to +6% decode speed).

### Exact Memory Budget (`6 × 128K`, `1× RTX 3090 24 GB`)
| Resource | Component | Footprint |
|---|---|---:|
| **VRAM** | `UD-IQ4_XS` experts (`10,240/10,240` resident) + dense trunk | `~18.5 GiB` |
| **VRAM** | `6` batch slot sessions (`--kv-resident 8192` + GDN state) | `2.03 GiB` (`0.34 GiB`/slot) |
| **VRAM** | DFlash2 `q4sel` + draft head + ring (`294 MiB`) + W64 buffers (`298 MiB`) | `~0.58 GiB` |
| **VRAM** | CUDA graph captures (`c=1..6`, 0 evictions) | `~0.16–0.20 GiB` |
| **VRAM** | **Remaining free headroom** | **`~0.93–1.10 GiB`** |
| **Host RAM** | `Q8_0` PLE table (`--ple-io ram`) | `20.3 GiB` |
| **Host RAM** | `6` slots pinned `128K` `int8` KV (`1.29 GiB`/slot) | `7.74 GiB` |
| **Host RAM** | Conversation cache (`--conversation-cache-mib 4096`) + overhead | `~5 GiB` |
| **Host RAM** | **Recommended system RAM** | **≥ 48–64 GB** |

---

## Step-by-Step Setup

### 1. Hardware & OS Prerequisites
- **GPU:** 1× NVIDIA RTX 3090 24 GB (`sm_86`, PCIe Gen4 x16 recommended)
- **System RAM:** ≥ 48 GB (64 GB recommended; `ulimit -l unlimited` or systemd `LimitMEMLOCK=infinity`)
- **Software:** Linux x86_64, NVIDIA driver supporting CUDA 12.8+, Docker (for clean CUDA 12.8.1 build), Python 3.10+

### 2. Build Native `sm_86` Wide-64 Strata (`v0.1.78` + PR `#8948`)
```bash
export STRATA_HOME="$HOME/strata-qwen4"
./build.sh
```
This clones `Niko1221/Strata`, checks out PR `#8948` (`04b40e2ad`; or set `STRATA_REF=main` once merged), builds with:
- `-DSTRATA_GEOMETRY=q4_lite`
- `-DSTRATA_WINDOW_MAX_T=64` (Wide-64 verification)
- `-DCMAKE_CUDA_ARCHITECTURES=86-real`
and bundles `libcudart.so.12`, `libcublas.so.12`, and `libcublasLt.so.12` alongside the `strata` binary in `$STRATA_HOME/bin-sm86-w64`.

### 3. Prepare Model Weights & Packs
Place your Qwen4-35B-A3B files under `$STRATA_HOME/models/`:
1. **Trunk GGUF (`UD-IQ4_XS`):** `$STRATA_HOME/models/trunk40-UD-IQ4_XS.gguf`
2. **PLE / Engram GGUF (`Q8_0`):** `$STRATA_HOME/models/Qwen4-35B-A3B-engram-Q8_0.gguf_file`
3. **Pack metadata (`pack/`):**
   ```bash
   python3 "$STRATA_HOME/src/Strata/terminal/tools/iq_pack.py" \
     --gguf "$STRATA_HOME/models/trunk40-UD-IQ4_XS.gguf" \
     --out "$STRATA_HOME/models/pack" \
     --compat-bf16
   ```
4. **DFlash2 `Q4_0` + `Q4_0` selector (`dflash2-q4sel.pack`, `213 MiB`):**
   ```bash
   python3 "$STRATA_HOME/src/Strata/terminal/tools/dflash2_pack.py" \
     /path/to/dflash2/model.safetensors \
     /path/to/dflash2/config.json \
     "$STRATA_HOME/models/dflash2-q4sel.pack" \
     --q4_0 --q4_0-selector
   ```
   *(Or convert an existing `Q4_0` pack's BF16 selector with `--convert-selector in.pack out.pack`.)*
5. **Expert profile (`expert-profile-40x256.bin`):**
   Generate a neutral profile (or real workload profile) via `terminal/tools/qwen4_neutral_profile.py` / `make_profile.py` into `$STRATA_HOME/models/expert-profile-40x256.bin`.
6. **Draft vocabulary (`draft_vocab_en.bin`):** Included with Strata (`$STRATA_HOME/models/draft_vocab_en.bin` or from Strata's release `data/draft_vocab_en.bin`).
7. **Tokenizer:** Extracted to `$STRATA_HOME/models/pack/tokenizer` (created automatically by `iq_pack.py`).

### 4. Launch `6 × 128K` Server
```bash
# Default: 6 lanes x 128K ctx, --kv-resident 8192, BATCH_DF2=0, STRATA_TIER2_FAST=1, EFFORT=off
./serve.sh
```
Useful overrides:
```bash
# 6 lanes x 64K ctx (1,577 MiB free VRAM, 428 tok/s @ c=6)
MAX_CTX=65536 ./serve.sh

# Enable reasoning / thinking by default
EFFORT=high ./serve.sh

# Bit-exact PR #8948 defaults (disable Tier-2 fast math)
TIER2_FAST=0 ./serve.sh
```

For production, adapt [systemd/qwen4-strata.service.example](systemd/qwen4-strata.service.example) (`LimitMEMLOCK=infinity` is important so the `20.3 GiB` PLE stays locked in RAM).

### 5. Verify & Benchmark
```bash
python3 bench/smoke_6x128k.py --url http://127.0.0.1:18038
```

## Related Upstream Links
- [Niko1221/Strata](https://github.com/Niko1221/Strata)
- [PR #8948](https://github.com/Niko1221/Strata/pull/8948) (`sm_86` performance defaults + `STRATA_TIER2_FAST=1` + `KV_STREAM_FAST` + `KV_HOST_LAZY`)
- [PR #8860](https://github.com/Niko1221/Strata/pull/8860) (Consolidated 8-PR opt-in stack)
- [PR #9128](https://github.com/Niko1221/Strata/pull/9128) (`dense_i8_tc_mmvq` `T=33..64` fix for `T=8` builds)

## License
MIT
