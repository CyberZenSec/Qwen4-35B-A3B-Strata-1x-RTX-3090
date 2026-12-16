# Qwen4-35B-A3B on 1× RTX 3090 24 GB — 8 Lanes × 128K Context (`1.05M` Total Ctx, Strata `v0.2.32` `W64`)

Reproducible recipe for serving **Qwen4-35B-A3B (`UD-IQ4_XS`)** at **8 concurrent lanes × 128K context (`1,048,576` total slot context)** on a **single NVIDIA RTX 3090 24 GB (`sm_86`)** while keeping **100% of MoE experts (`10,240 / 10,240`) resident in VRAM** with zero evictions and **`1,055 MiB` VRAM still free**.

> **What changed in Strata `v0.2.32` (`5b5df5c`, engine `0.1.81` + Control `0.1.82`):**  
> Upstream merged **[#9141](https://github.com/Niko1221/Strata/pull/9141)** (which also landed our **[#9128](https://github.com/Niko1221/Strata/pull/9128)** `dense_i8_tc_mmvq` fix in `b3ce5d1f35`). Enabling `STRATA_NATIVE_DENSE_ARENA=1` + `STRATA_CUDA_STACK_BYTES=256` + `STRATA_SHARED_KV_POOL=1` + `STRATA_PREFIX_COW=1` reclaims **`+632–846 MiB` of VRAM** on the 3090 — turning **`8 × 128K`** from a partial-VRAM spill (`10,026/10,240` experts on `0.1.78`) into a **100% GPU-expert (`10,240/10,240`) `392.5 tok/s` @ `c=8`** configuration!

## Verified Results (`1× RTX 3090 24 GB`, `sm_86`, CUDA `12.8.93`, GCC `13.3.0`)

Engine: **`Strata v0.2.32` (`5b5df5c`, engine `0.1.81`, Control `0.1.82`)**, native `sm_86-real`, `q4_lite`, `W64` (`-DSTRATA_WINDOW_MAX_T=64`), AVX-VNNI  
Quants: **`UD-IQ4_XS`** trunk (`10,240/10,240` GPU experts) · **`Q8_0`** Engram/PLE (RAM-locked) · **`int8`** KV (`--kv-resident 8192` + streamed host KV) · **`DFlash2 Q4_0` + `Q4_0` selector** (`213 MiB`) + **`W64` suffix draft**

### `Strata v0.2.32` A/B (`UD-IQ4_XS`, `10,240/10,240` GPU Experts, Same-Prompt Suite)
| Build / Config | Free VRAM | Solo Code / JSON / Prose | 4.7K / 19.3K Prefill | `c=4` Agg | `c=6` Agg | `c=8` Agg | Tool Call |
|---|---:|---|---:|---:|---:|---:|:---:|
| **`v0.2.32` `W64` `6×128K` (`16K` hot KV, `BATCH_DF2=0`)** *(default, best 16K ctx)* | **`1,179 MiB`** | `335.2` *(at 15.7K ctx, `98.3%` VRAM KV hit)* | `4,998 / 5,814` | `249.7` *(15.7K)* | **`279.7`** *(15.7K)* | — | **PASS** |
| **`v0.2.32` `W64` `8×128K` (`8K` hot KV, `BATCH_DF2=0`)** *(max lanes)* | **`1,055 MiB`** | `376.8` / `345.9` / `265.9` | **`4,987 / 5,783`** | **`312.3`** (`78.1/l`) | `355.6` (`59.3/l`) | `392.5` (`49.1/l`) | **PASS** |
| `v0.2.32` `W64` `8×128K` (`8K` hot KV, `WIDE_DF2=1`, `MAX_ACTIVE=4`) *(short ctx only)* | `737 MiB` | `331.9` *(code dec)* · `c=2`: **`308.3`** · `c=3`: **`334.0`** | `4,987 / 5,783` | `303.5` (`75.9/l`) | **`369.7`** (`61.6/l`) | **`402.1`** (`50.3/l`) | **PASS** |
| **`v0.2.32` `W64` `6×128K` + `#9141` flags** *(max headroom)* | **`1,753 MiB`** | `385.2` / `347.7` / `266.4` | **`4,998 / 5,814`** | `308.5` (`77.1/l`) | **`362.0`** (`60.3/l`) | — | **PASS** |
| Official prebuilt `v0.2.32` (`0.1.81` `W16`) `6×128K` + `#9141` | **`1,967 MiB`** | `379.1` / `392.5` / **`280.0`** | `4,755 / 5,327` | `282.1` (`70.5/l`) | `337.8` (`56.3/l`) | — | **PASS** |
| Official prebuilt `v0.2.32` (`0.1.81` `W16`) `6×128K` stock | `1,319 MiB` | `340.4` / `368.8` / `275.5` | `4,360 / 5,074` | `225.1` (`56.3/l`) | `314.5` (`52.4/l`) | — | **PASS** |
| Previous `0.1.78` + PR `#8948` `W64` `6×128K` (`P2=0`) | `1,121 MiB` | **`460.6` / `417.6`** / `273.3` | `4,882 / 5,797` | `275.5` (`68.9/l`) | `341.6` (`56.9/l`) | — | **PASS** |

*Full JSON receipts: [results/sm86_v0232_results.json](results/sm86_v0232_results.json) (and earlier `#8948` deep-context receipts in [results/sm86_pr8948_results.json](results/sm86_pr8948_results.json)).*

### Deep `122K` Context & Earlier `0.1.78` Reference Sweeps
| Workload / Config | Throughput | Resident Experts | Notes |
|---|---:|---:|---|
| **`122K` Prefill + Mid-Haystack Needle (`121,880` tok)** | **`6,496.8 tok/s`** (`18.76s`) | **`10,240 / 10,240` (100%)** | Needle `ORION-9173402` **PASS** |
| **Decode AT `122K` KV depth (`--kv-resident 8192`)** | **`218.7 tok/s`** (`2.27 tok/rd`) | **`10,240 / 10,240` (100%)** | Beats `--kv-grow` (`206.1 tok/s`, `9,598/10,240` experts) |
| `2` lanes × `128K` (VRAM-only KV, no streaming) | `189.7 tok/s` agg @ `c=2` | `9,031 / 10,240` (88.2%) | Lending `3.09 GiB` VRAM to KV hurts throughput |

---

## Why 8 Lanes × 128K Fits at 100% GPU Experts (The Key Tricks)

Five choices make `8 × 128K` work on 24 GB VRAM without evicting a single expert:

1. **`v0.2.32` (`#9141`) VRAM Reclamation (`STRATA_NATIVE_DENSE_ARENA=1` + `STRATA_CUDA_STACK_BYTES=256`):**
   - Reclaims **`+632–846 MiB` of VRAM** compared to `0.1.78`, which pays for 2 extra batch slot sessions (`+0.68 GiB`) while keeping **`10,240 / 10,240` experts on GPU** and **`1,055 MiB` VRAM free**.
2. **Streamed `int8` KV (`--kv int8 --kv-resident 8192`) + `STRATA_KV_STREAM_FAST=1` & `STRATA_KV_HOST_LAZY=1` + `STRATA_SHARED_KV_POOL=1` & `STRATA_PREFIX_COW=1`:**
   - Holding `128K` `int8` KV in VRAM costs **`1.55 GiB` per slot** — even 2 lanes steal `3.09 GiB` from the expert cache (`9,031/10,240` experts → `189.7 tok/s` @ `c=2`).
   - Pinning only the hot `8,192` tokens per lane in VRAM (`0.34 GiB`/slot, `2.71 GiB` total for 8 lanes) and lazily pinning the full `128K` (`1.29 GiB`/slot, `10.32 GiB` total) in host RAM keeps **all `10,240 / 10,240` experts on GPU**.
   - Even at `122K` filled context depth, streamed KV (`218.7 tok/s`) **beats** full-VRAM `--kv-grow` (`206.1 tok/s`) because avoiding expert evictions saves far more latency than PCIe Gen4 KV streaming costs.
3. **Compact `Q4_0` DFlash2 + `Q4_0` Selector (`dflash2-q4sel.pack`, `213 MiB`) + `--draft-fallback none`:**
   - Uses ~`294 MiB` total drafter VRAM including 40.5K draft head & ring (`--draft-tap block-input --spec 8 --draft-conf 0.35`).
   - Note: `STRATA_PROMPT_ATTN_P2=3` is deliberately kept **OFF** because 8-bit `u8×s8` softmax can clip small `<1/510` attention weights on sharp system/tool prompts (see `#8948`).
4. **Why `6 × 128K` (`--kv-resident 16384`, `BATCH_DF2=0`) is the Balanced Default (vs `8 × 128K` `WIDE_DF2=1`):**
   - At `16K` context, `--kv-resident 16384` keeps **`95.6%–98.3%`** of KV reads in VRAM (vs `50%` at `--kv-resident 8192`), jumping `16K` decode `+21%` at `c=4` (`206 → 250 tok/s`) and `c=6` (`231 → 280 tok/s`) with **`1,179 MiB` free VRAM** and zero CUDA graph evictions.
   - Keeping `STRATA_BATCH_DF2=0` avoids two `16K`-context issues: (a) cached-prefix slot admission strips DFlash2's private KV log (`0.6%` acceptance on cached 16K prompts), and (b) 8 private drafter rings cut free VRAM to `737 MiB`, causing batch CUDA graph evictions.
   - For short-context (`<8K`) high-concurrency workloads, `BATCH=8 KV_RESIDENT=8192 BATCH_DF2=1 BATCH_WIDE_DF2=1 DF2_MAX_ACTIVE=4` eliminates the `c=2` dip (`308 tok/s`) and peaks at **`402.1 tok/s` @ `c=8`** (`STRATA_BATCH_WIDE_DF2=1` is required on `sm_86` with `--spec 8`).
5. **RAM-locked `Q8_0` Engram/PLE (`--ple-io ram` + `LimitMEMLOCK=infinity`) & Text-Only (`0 MiB` vision):**
   - Keeps the `20.3 GiB` PLE table locked in host RAM with zero VRAM footprint and avoids page-reclaim stalls.

### Exact Memory Budget (`8 × 128K`, `1× RTX 3090 24 GB`, `v0.2.32` `W64`)
| Resource | Component | Footprint (`8×128K`) | Footprint (`6×128K`) |
|---|---|---:|---:|
| **VRAM** | `UD-IQ4_XS` experts (`10,240/10,240` resident) + dense arena | `~17.9 GiB` | `~17.9 GiB` |
| **VRAM** | Batch slot sessions (`--kv-resident 8192` + GDN state) | `2.71 GiB` (`8 × 0.34`) | `2.03 GiB` (`6 × 0.34`) |
| **VRAM** | DFlash2 `q4sel` (`294 MiB`) + W64 verify buffers (`298 MiB`) | `~0.58 GiB` | `~0.58 GiB` |
| **VRAM** | **Remaining free headroom** | **`1,055 MiB`** | **`1,753 MiB`** |
| **Host RAM** | `Q8_0` PLE table (`--ple-io ram`) | `20.3 GiB` | `20.3 GiB` |
| **Host RAM** | Pinned `128K` `int8` KV (`1.29 GiB`/slot) | `10.32 GiB` | `7.74 GiB` |
| **Host RAM** | Conversation cache (`--conversation-cache-mib 4096`) + overhead | `~5 GiB` | `~5 GiB` |
| **Host RAM** | **Recommended system RAM** | **≥ 48–64 GB** | **≥ 48–64 GB** |

---

## Step-by-Step Setup

### 1. Hardware & OS Prerequisites
- **GPU:** 1× NVIDIA RTX 3090 24 GB (`sm_86`, PCIe Gen4 x16 recommended)
- **System RAM:** ≥ 48 GB (64 GB recommended; `ulimit -l unlimited` or systemd `LimitMEMLOCK=infinity`)
- **Software:** Linux x86_64, NVIDIA driver supporting CUDA 12.8+, Docker (for clean CUDA 12.8.1 build), Python 3.10+

### 2. Build Native `sm_86` Wide-64 Strata (`v0.2.32` / engine `0.1.81`)
```bash
export STRATA_HOME="$HOME/strata-qwen4"
./build.sh
```
This clones `Niko1221/Strata` at tag `v0.2.32` (`5b5df5c`), builds with:
- `-DSTRATA_GEOMETRY=q4_lite`
- `-DSTRATA_WINDOW_MAX_T=64` (Wide-64 verification — faster prefill & `c=4..8` batching than the prebuilt `W16` release binary)
- `-DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_PORTABLE=OFF`
- `-DCMAKE_CUDA_ARCHITECTURES=86-real`

and bundles `libcudart.so.12`, `libcublas.so.12`, and `libcublasLt.so.12` alongside the `strata` binary in `$STRATA_HOME/bin-sm86-w64`.

*(Quick alternative: if you don't want to compile, download `strata-q4-lite-0.1.81-linux-x86_64-cuda-cuda12.tar.gz` and `strata-control-0.1.82-linux-x86_64.tar.gz` from [Strata v0.2.32](https://github.com/Niko1221/Strata/releases/tag/v0.2.32) — it gives `1,967 MiB` free VRAM at `6×128K`, `379/393/280` solo, and `337.8` @ `c=6` out of the box.)*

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
6. **Draft vocabulary (`draft_vocab_en.bin`):** Included with Strata (`data/draft_vocab_en.bin`).
7. **Tokenizer:** Extracted to `$STRATA_HOME/models/pack/tokenizer` (created automatically by `iq_pack.py`).

### 4. Launch `8 × 128K` Server
```bash
# Default: 8 lanes x 128K ctx (1.05M total), --kv-resident 8192, BATCH_DF2=0, PR9141_TUNED=1, EFFORT=off
./serve.sh
```
Useful overrides:
```bash
# 6 lanes x 128K ctx (1,753 MiB free VRAM, 362 tok/s @ c=6, 5,814 tok/s 19K prefill)
BATCH=6 ./serve.sh

# Enable reasoning / thinking by default
EFFORT=high ./serve.sh

# Stock v0.2.32 sm_86 defaults only (disable #9141 opt-in flags)
PR9141_TUNED=0 ./serve.sh
```

For production, adapt [systemd/qwen4-strata.service.example](systemd/qwen4-strata.service.example) (`LimitMEMLOCK=infinity` is important so the `20.3 GiB` PLE stays locked in RAM).

### 5. Verify & Benchmark
```bash
python3 bench/smoke_6x128k.py --url http://127.0.0.1:18038
```

## Related Upstream Links
- [Niko1221/Strata v0.2.32](https://github.com/Niko1221/Strata/releases/tag/v0.2.32) (Engine `0.1.81`, Control `0.1.82`)
- [PR #9141](https://github.com/Niko1221/Strata/pull/9141) *(merged in `v0.2.32`)* — Consolidated CUDA performance, VRAM reclamation & serving stack
- [PR #9128](https://github.com/Niko1221/Strata/pull/9128) *(shipped in `v0.2.32`, commit `b3ce5d1f35`)* — `dense_i8_tc_mmvq` `T=33..64` fix
- [PR #8948](https://github.com/Niko1221/Strata/pull/8948) — Opt-in `sm_86` presets & `PROMPT_ATTN_P2=3` tool-call findings
- Companion AMD recipe: [CyberZenSec/Qwen4-35B-A3B-Strata-1x-R9700](https://github.com/CyberZenSec/Qwen4-35B-A3B-Strata-1x-R9700)

## License
MIT
