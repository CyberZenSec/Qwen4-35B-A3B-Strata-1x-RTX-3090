# Qwen4-35B-A3B on 1× RTX 3090 24 GB — 6×128K (`428 tok/s` @ `c=6`, `1,733 MiB` Free VRAM) & 8×128K (`1.05M` Ctx), Strata `v0.2.33` `W64`

![NVIDIA RTX 3090 24 GB — Qwen4-35B-A3B 428.2 tok/s @ c=6](assets/rtx3090-428tps-twitter.png)

Reproducible recipe for serving **Qwen4-35B-A3B (`UD-IQ4_XS`)** on a **single NVIDIA RTX 3090 24 GB (`sm_86`)** while keeping **100% of MoE experts (`10,240 / 10,240`) resident in VRAM** with the **`zero-doorbell` CUDA graph active**, **zero CUDA graph evictions**, and up to **`428.2 tok/s` aggregate decode at `c=6`** (`75.1 tok/s` per stream, `1,221 MiB` startup free VRAM).

> **What's new in `Strata v0.2.33` (`4f07a6b`) + Optimization Bridge:**
> - **`STRATA_RTX30_Q4_EXACT=1` (`+514 MiB` startup / `+624 MiB` end-of-sweep free VRAM):** `v0.2.33`'s `CUDA_MODULE_LOADING=LAZY` (`+277 MiB`) + `STRATA_SLOT_SLIM=1` (`+237 MiB`) jump `6×128K @ 12K` free VRAM from `1,219 → 1,733 MiB` startup and `299 → 923 MiB` after full multi-lane sweeps (**`3.1×` more headroom**, `10,240/10,240` GPU experts + `zero-doorbell` ON, `0` graph evictions).
> - **Critical `v0.2.33` `c=6` Uncap (`STRATA_RTX30_Q4_DF2_CAP=0 STRATA_RTX30_Q4_SERVE_FAIR=0`, auto-applied in `serve.sh`):** Default `STRATA_RTX30_Q4_EXACT=1` silently caps `BATCH_DF2` at 4 active slots and throttles drafts above a 35 ms writer gap (`c=6` drops `403.3 → 378.4 tok/s`, `-6.2%`). Disabling those two guards immediately restores `c=4` (`336.8 → 376.3 tok/s`, `+11.7%`) and `c=6` (`378.4 → 405.4 tok/s` cold).
> - **Opt-in `RTX30_FAST=1` (`STRATA_RTX30_Q4=1`):** Verified `16/16` clean on deterministic JSON/tool/math probes (`7.6s`) and lifts solo JSON by **`+15.9%`** (`363 → 421 tok/s`).
> - **What's carried over from `v0.2.32`:** Fixed-width batch DFlash2 (`MAXX=3, CONF=0, SUFFIX=0`, `0` graph evictions, up to **`428.2 tok/s` @ `c=6`**), sweet-spot `--kv-resident 12288` + `--vram-reserve-mib 768`, and upstream [PR #9141](https://github.com/Niko1221/Strata/pull/9141) / [PR #9128](https://github.com/Niko1221/Strata/pull/9128) (plus defensive [PR #9924](https://github.com/Niko1221/Strata/pull/9924)).

## Verified Results (`1× RTX 3090 24 GB`, `sm_86`, CUDA `12.8.93`, GCC `13.3.0`)

Engine: **`Strata v0.2.32` (`5b5df5c`, engine `0.1.81`, Control `0.1.82`)**, native `sm_86-real`, `q4_lite`, `W64` (`-DSTRATA_WINDOW_MAX_T=64`), AVX-VNNI  
Quants: **`UD-IQ4_XS`** trunk (`10,240/10,240` GPU experts) · **`Q8_0`** Engram/PLE (RAM-locked) · **`int8`** KV (`--kv-resident 12288` default + streamed host KV up to `128K`/lane) · **`DFlash2 Q4_0` + `Q4_0` selector** (`213 MiB`) + **`W64` suffix draft**

### Default Preset Live Sweep: `6 × 128K` Fixed-Width Batch DFlash2 (`12K` Hot KV, `MAXX=3, CONF=0, SUFFIX=0`)
*`400` output tokens/stream, `temp=0.7`, code prompts, `10,240/10,240` GPU experts (`zero-doorbell` ON), `0` CUDA graph evictions:*

| Concurrency | Short (`42` tok) Agg / Stream / Wall (TTFT) | `BDONE` Drafts (`acc/off`) | Cached `15.5K` (`87.2%` KV hit) Agg / Stream / Wall (TTFT) |
|---:|---|---:|---|
| **`c=1`** | `292.6`–`324.9` / `291.8`–`324.1` / `276.0`–`304.9` (`81 ms`) | `266 / 528` (`50.4%`) | `295.1` / `294.3` / `173.9` (`944 ms`) |
| **`c=2`** | **`294.8`** / `156.3` / `292.2` (`88 ms`) | `271 / 489` (`55.4%`) | **`203.9`** / `119.4` / `202.0` (`520 ms`) |
| **`c=4`** | **`398.2`** / `104.1` / `393.2` (`164 ms`) | `1,021 / 1,713` (`59.6%`) | **`219.3`** / `68.3` / `210.1` (`1.42 s`) |
| **`c=6`** | **`428.2`** / `75.1` / **`424.4`** (`202 ms`) | `1,506 / 2,652` (`56.8%`) | **`237.3`** / `48.0` / `230.4` (`1.63 s`) |

### VRAM Headroom A/B (`6 × 128K` Fixed-Width `MAXX=3` — Why `768 MiB` Reserve + `12K` Hot KV Wins)
| Config | GPU Experts / Zero-Doorbell | Start → End Free VRAM | Short `c=1/2/4/6` | `15.5K` `c=1/2/4/6` | Notes |
|---|---|---|---:|---:|---|
| **`--vram-reserve-mib 768` + `12K` KV *(default)*** | **`10,240/10,240` / ON** | **`1,221 → 299 MiB`** | `324.9 / 294.0 / 358.2 / 390.5` *(peaks `428.2`)* | **`295.1 / 203.9 / 219.3 / 237.3`** | **`7.7×` more end VRAM, `+9.4%` @ `15.5K c=6`, `0` graph evictions** |
| `--vram-reserve-mib 768` + `16K` KV | `10,240/10,240` / ON | `941 → 39 MiB` | `323.5 / 291.6 / 357.3 / 414.4` | `296.3 / 199.6 / 217.8 / 216.9` | Only `39 MiB` margin left after full sweep (`93.1%` KV hit) |
| `--vram-reserve-mib 1024` + `16K` KV | `10,235/10,240` / **OFF** | `949 MiB` (`+8 MiB`) | `309.1 / 296.2 / 331.1 / 388.2` | — | Shaves 5 experts → loses `zero-doorbell` (`-10.5%` @ `c=4`) for `+8 MiB` |
| `--vram-reserve-mib 1536` + `16K` KV | `9,920/10,240` / **OFF** | `1,461 → 275 MiB` | `254.6 / 251.1 / 323.6 / 346.0` | `263.7 / 177.4 / 201.0 / 224.3` | `-10%` to `-22%` slower everywhere, less end VRAM than `768 / 12K` |

### `Strata v0.2.32` Presets Comparison (`UD-IQ4_XS`, `10,240/10,240` GPU Experts)
| Build / Config | Free VRAM | Solo Code / JSON / Prose | 4.7K / 19.3K Prefill | `c=4` Agg | `c=6` Agg | `c=8` Agg | Tool Call |
|---|---:|---|---:|---:|---:|---:|:---:|
| **`v0.2.32` `W64` `6×128K` (`12K` KV, Fixed `MAXX=3`)** *(default)* | **`1,221 MiB`** | `293–325` *(short)* · `295.1` *(15.5K)* | **`4,998 / 5,814`** | **`398.2`** (`104.1/l`) | **`428.2`** (`75.1/l`) | — | **PASS** |
| **`v0.2.32` `W64` `8×128K` (`8K` KV, `BATCH_DF2=0`)** *(max lanes)* | **`1,055 MiB`** | `376.8` / `345.9` / `265.9` | `4,987 / 5,783` | `312.3` (`78.1/l`) | `355.6` (`59.3/l`) | `392.5` (`49.1/l`) | **PASS** |
| `v0.2.32` `W64` `8×128K` (`8K` KV, `WIDE_DF2=1`, `MAX_ACTIVE=4`) | `737 MiB` | `331.9` · `c=2`: `308.3` · `c=3`: `334.0` | `4,987 / 5,783` | `303.5` (`75.9/l`) | `369.7` (`61.6/l`) | **`402.1`** (`50.3/l`) | **PASS** |
| **`v0.2.32` `W64` `6×128K` (`8K` KV, `BATCH_DF2=0`)** *(max headroom)* | **`1,753 MiB`** | `385.2` / `347.7` / `266.4` | **`4,998 / 5,814`** | `308.5` (`77.1/l`) | `362.0` (`60.3/l`) | — | **PASS** |
| Official prebuilt `v0.2.32` (`0.1.81` `W16`) `6×128K` + `#9141` | **`1,967 MiB`** | `379.1` / `392.5` / **`280.0`** | `4,755 / 5,327` | `282.1` (`70.5/l`) | `337.8` (`56.3/l`) | — | **PASS** |
| Official prebuilt `v0.2.32` (`0.1.81` `W16`) `6×128K` stock | `1,319 MiB` | `340.4` / `368.8` / `275.5` | `4,360 / 5,074` | `225.1` (`56.3/l`) | `314.5` (`52.4/l`) | — | **PASS** |
| Previous `0.1.78` + PR `#8948` `W64` `6×128K` (`P2=0`) | `1,121 MiB` | **`460.6` / `417.6`** / `273.3` | `4,882 / 5,797` | `275.5` (`68.9/l`) | `341.6` (`56.9/l`) | — | **PASS** |

*Full JSON receipts: [results/sm86_v0233_bridge_results.json](results/sm86_v0233_bridge_results.json), [results/sm86_v0232_results.json](results/sm86_v0232_results.json), and [results/sm86_pr8948_results.json](results/sm86_pr8948_results.json).*

### `Strata v0.2.33` (`4f07a6b`) & Follow-Up Optimization Bridge (`1× RTX 3090 24 GB`, `10,240/10,240` Experts, `zero-doorbell` ON, `0` Evictions)
| Arm (`UD-IQ4_XS`, `sm_86` `W64`, `temp=0`, `seed=42`) | Start → End Free VRAM | Captures | Solo (`code/json/prose`) | Prefill (`4.7K / 19.3K`) | Short `c=2 / 4 / 6 (/ 8)` | Cached `19.3K` `c=1(str) / 2 / 4 / 6` | 41-pt Quality |
|---|---|---:|---|---:|---:|---:|---|
| **`v0.2.32` baseline** (`6×128K @ 12K`, warm) | `1,221 → 147 MiB` | `44+` | `402.8 / 432.1 / 273.6` | `4,950 / 5,983` | `302.2 / 391.9 / 420.0` | `313.6s / 133.8 / 134.3 / 125.8` | `40/41` |
| **`v0.2.33` stock** (`4f07a6b`, same env, cold) | `1,219 → 299 MiB` | `44` | `378.6 / 346.4 / 266.5` | `4,929 / 5,927` | `301.3 / 362.0 / 403.3` | `334.5s / 123.0 / 125.2 / 107.4` | — |
| **`v0.2.33` + `RTX30_Q4_EXACT=1` uncapped** (`DF2_CAP=0 SERVE_FAIR=0`) | **`1,733 → 923 MiB`** (`+624` end) | `38` | `395.9 / 363.3 / 274.8` | `4,917 / 5,586` | `281.4 / 376.3 / 405.4` | `323.3s / 115.9 / 121.4 / 103.0` | — |
| **`v0.2.33` + `RTX30_Q4=1` fast uncapped** | **`1,733 → 897 MiB`** | `43` | `396.5 / 421.1 / 274.8` | `4,926 / 5,543` | `278.7 / 360.2 / 401.9` | `282.0s / 122.2 / 122.9 / 109.3` | **`16/16`** probe |
| **Fixed-graph prefix + adaptive DF2 (`L3-v1`)** `6×128K @ 12K` *(warm)* | **`1,733 → 1,479 MiB`** (**`10×` live**) | **`9`** (`-79.5%`) | **`412.8 / 442.2 / 272.8`** | **`4,981 / 6,078`** | `229.0 / 380.3 / 402.0` *(cold `c=6`: `416.9`)* | **`373.4s`** `/ 114.6 / 114.4 / 113.3` | — |
| **Fixed-graph (`L3-v1`) `6×128K @ 20K`** *(`24K` also fits: `865→619 MiB`)* | **`1,159 → 883 MiB`** | **`9`** | **`413.5 / 443.4 / 272.9`** | **`4,997 / 6,007`** | `300.2 / 281.3 / 413.1` | `341.9s / 97.9 / 110.3 / 106.2` | **`40/41` + `4/4` + `6/6`** |
| **Fixed-graph (`L3-v1`) `8×128K @ 12K` + `BATCH_DF2=1`** | **`951 → 673 MiB`** (`4.6×` live) | **`12`** | **`411.7 / 439.6 / 271.4`** | `4,962 / 6,016` | `299.9 / 310.6 / 411.7 / 385.2` *(cold `c=8`: **`402.4`**)* | `340.5s / 127.3 / 104.9 / 105.9` | — |
| **Fixed-graph `slack=1` (`L3-v2`) + `STRATA_CKPT_GDN_BF16=1` (`L4`)** `6×128K @ 12K` *(warm)* | **`1,733 → 935 MiB`** (`6.4×` live, **`-29.4%` host RAM**) | `38` | **`412.1 / 443.3 / 272.9`** | `4,903 / 5,986` | `285.8 / 363.1 / 398.9` *(cold: `298.5/371.9/401.0`)* | `315.0s /` **`136.3 / 138.9`** `/ 122.0` | **`40/41` + `4/4` + `6/6`** |

*Note on `19.3K` `c=6`: at `19.3K` depth, `--kv-resident 12288` already achieves **`97.4%` VRAM KV hit rate** (QSA sparse attention only reads top-K blocks + sliding window); wall throughput is dominated by serialized suffix prefill/cache-restore across 6 concurrent lanes (~5.1s of 9.7s wall), while pure decode sustains `~264 tok/s` agg (`43.9/lane`).*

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
4. **Why Fixed-Width Batch DFlash2 (`MAXX=3, CONF=0, SUFFIX=0`) + `--kv-resident 12288` Is the New Default:**
   - Default variable-width `conf=0.35` batch DFlash2 generates too many `(active_slots, draft_len)` CUDA graph shapes and thrashes graph evictions (`20+` evictions). Locking batch DFlash2 to fixed width (`STRATA_BATCH_DF2_CONF=0`, `STRATA_BATCH_DF2_MAXX=3`, `STRATA_BATCH_SUFFIX=0`) drops graph evictions to **`0`** and pushes `6×128K` to **`398.2 tok/s` @ `c=4`** and **`428.2 tok/s` @ `c=6`** (`55–60%` `BDONE` acceptance).
   - Keeping `--vram-reserve-mib 768` preserves **100% GPU experts (`10,240/10,240`) + the `zero-doorbell` CUDA graph** (bumping reserve to `1024` shaves 5 experts and disables `zero-doorbell` for `-10.5%` @ `c=4`; `1536` drops decode `-10%` to `-22%`).
   - Pairing `--vram-reserve-mib 768` with `--kv-resident 12288` frees **`+280 MiB`** vs `16K` hot KV (`1,221 MiB` startup free → `299–859 MiB` free after full sweeps, **`7.7×`** more margin) while still hitting **`87.2%`** VRAM KV reads at `15.5K` ctx and beating `16K` hot KV by **`+9.4%`** at `15.5K c=6` (`237.3` vs `216.9 tok/s`, `-500 ms` TTFT).
   - Note: `STRATA_BATCH_WIDE_DF2=1` is required on `sm_86` with `--spec 8` (`win_cap=64`). Optional defensive ring-log stash preservation is available in [PR #9924](https://github.com/Niko1221/Strata/pull/9924).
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

### 2. Build Native `sm_86` Wide-64 Strata (`v0.2.33` / `4f07a6b`)
```bash
export STRATA_HOME="$HOME/strata-qwen4"
./build.sh
```
This clones `Niko1221/Strata` at tag `v0.2.33` (`4f07a6b`), builds with:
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

### 4. Launch `6 × 128K` Server (Default)
```bash
# Default: 6 lanes x 128K ctx (786K total), --kv-resident 12288, fixed-width batch DFlash2 (MAXX=3, CONF=0, SUFFIX=0), PR9141_TUNED=1
./serve.sh
```
Useful overrides:
```bash
# Optional: build with defensive DFlash2 stash-preservation PR #9924
STRATA_REF=pull/9924/head ./build.sh

# 8 lanes x 128K ctx (1.05M total, 1,055 MiB free VRAM, 392.5 tok/s @ c=8)
BATCH=8 KV_RESIDENT=8192 BATCH_DF2=0 ./serve.sh

# Peak solo / 16K hot-KV mode without batch drafting (1,179 MiB free VRAM, 98% VRAM KV hit at 16K)
BATCH=6 KV_RESIDENT=16384 BATCH_DF2=0 ./serve.sh

# Enable reasoning / thinking by default
EFFORT=high ./serve.sh
```

For production, adapt [systemd/qwen4-strata.service.example](systemd/qwen4-strata.service.example) (`LimitMEMLOCK=infinity` is important so the `20.3 GiB` PLE stays locked in RAM).

### 5. Verify & Benchmark
```bash
python3 bench/smoke_6x128k.py --url http://127.0.0.1:18038
```

## Related Upstream Links
- [Niko1221/Strata v0.2.33](https://github.com/Niko1221/Strata/releases/tag/v0.2.33) / [v0.2.32](https://github.com/Niko1221/Strata/releases/tag/v0.2.32) (`STRATA_RTX30_Q4_EXACT`, `CUDA_MODULE_LOADING=LAZY`, `STRATA_SLOT_SLIM`)
- [PR #9924](https://github.com/Niko1221/Strata/pull/9924) *(open)* — Defensive DFlash2 ring-log stash preservation across batch slot give-back & state copies
- [PR #9141](https://github.com/Niko1221/Strata/pull/9141) *(merged in `v0.2.32`)* — Consolidated CUDA performance, VRAM reclamation & serving stack
- [PR #9128](https://github.com/Niko1221/Strata/pull/9128) *(shipped in `v0.2.32`, commit `b3ce5d1f35`)* — `dense_i8_tc_mmvq` `T=33..64` fix
- [PR #8948](https://github.com/Niko1221/Strata/pull/8948) — Opt-in `sm_86` presets & `PROMPT_ATTN_P2=3` tool-call findings
- Companion AMD recipe: [CyberZenSec/Qwen4-35B-A3B-Strata-1x-R9700](https://github.com/CyberZenSec/Qwen4-35B-A3B-Strata-1x-R9700)

## License
MIT
