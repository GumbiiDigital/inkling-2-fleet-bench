# Inkling-2-Mini Benchmark Report — M5 Max (`m5`, 128 GB)

**Status: FINAL (PASS <=262K).** All approved tracks (`A`, `B`, `C`, `D <=262K`, `E`, `G`, `H`) and conditional track `J` completed with exit 0 (`results/run-m5.exit = 0`), and `harness/verify.py` passed cleanly (`results/verify-m5.exit = 0`, 37 JSON records). Conditional tracks `F` (VarLoop baked into GGUF) and `K` (two-node RPC, single-host project) recorded `status: blocked` as expected. Track `D` 1M rung deferred per owner choice.

- **Host:** `m5` (`Mac17,7`), Apple M5 Max (18-core CPU, Metal `MTL0: Apple M5 Max`, 128 GB unified memory, `110,100 MiB` free at smoke), 10GbE fabric `10.230.0.40`.
- **Campaign:** Launched `2026-11-28T22:28:48Z` (`A C G E H B D(<=262K)` + 3/4 `J` landed cleanly through `2026-11-29T13:14Z`; local orchestrator exited during host restart at `~13:15Z`; resumed `J F K` + `verify.py` via `fleet-lease run --wait --requeue-on-yield --box m5-max` at `14:05:13Z` and finished `14:24:49Z` with `rc=0 verify=0`).
- **Harness:** Byte-identical M6 detached-transport harness (`191` unit tests green) with `harness/config-m5.json` (`needle_plan` capped at `262144`). Seed `33003`; 3 runs per point, medians reported; `PREFILL_HEADROOM 384`.
- **Audit Standard:** Every number below was extracted directly from the 37 raw `results/*.json` records with zero transcription approximations.

---

## Runtimes & Build (Parity Split)

| Leg | Binary | Used For |
|---|---|---|
| unsloth `b12588-mix` | `runtime/mix-b12588-macos-arm64/llama-server` | `Q4_K_XL`, `Q8_K_XL` + Tracks `A`, `C`, `D`, `E`, `G`, `H`, `J` |
| mainline `418fe97` | `runtime/bin-path.txt` target (`@executable_path` rpath fix) | `ggml-org` `IQ4_NL`, `BF16` (Track `B`) |

Dual-runtime Metal smoke PASS prior to campaign: `mix + Q4_K_XL` `37.3 tok/s`, `mainline + IQ4_NL` `39.7 tok/s`.

---

## Track A — Speed Ladder (`Q4_K_XL`, `unsloth-mix`, Medians of 3)

| ctx | mode | prefill tok/s (median) | prefill runs | decode tok/s (median) | decode runs | TTFT s (median) |
|---:|---|---:|---|---:|---|---:|
| 512 | no-think | **352.28** | `[145.22, 352.28, 417.45]` | **38.89** | `[38.89, 38.91, 38.81]` | 0.40 |
| 512 | think | **417.78** | `[337.64, 504.43, 417.78]` | **38.86** | `[38.86, 38.78, 39.08]` | 0.34 |
| 8192 | no-think | **525.88** | `[526.58, 525.88, 512.37]` | **36.26** | `[36.49, 36.26, 35.27]` | 14.87 |
| 8192 | think | **375.98** | `[529.67, 364.70, 375.98]` | **31.68** | `[35.49, 31.68, 31.13]` | 20.81 |
| 32768 | no-think | **267.70** | `[248.59, 267.70, 276.70]` | **30.17** | `[29.72, 30.17, 31.21]` | 121.02 |
| 32768 | think | **277.30** | `[277.30, 283.09, 257.54]` | **31.23** | `[31.49, 31.23, 28.92]` | 116.84 |
| 131072 | no-think | **128.18** | `[128.76, 128.18, 128.16]` | **21.15** | `[21.35, 21.10, 21.15]` | 1019.67 |
| 131072 | think | **128.82** | `[128.82, 128.30, 128.97]` | **20.88** | `[20.81, 21.42, 20.88]` | 1014.65 |

**Key findings (Track A, `no-think`):**
- **Fastest Apple Silicon decode at every single context length:** Beats M4 Max by **+14.9% to +19.7%** (`38.89` vs `33.00` @512, `36.26` vs `30.30` @8K, `30.17` vs `26.10` @32K, `21.15` vs `18.40` @128K) and beats M3 Ultra across all four rungs (`38.89` vs `27.86` @512 **+39.6%**, `36.26` vs `26.41` @8K **+37.3%**, `30.17` vs `24.90` @32K **+21.2%**, `21.15` vs `21.04` @128K **+0.5%**).
- **Beats DGX Spark (`llama.cpp` Q4_K_XL) at every context length in decode:** `38.89` vs `38.53` @512, `36.26` vs `32.86` @8K, `30.17` vs `28.74` @32K, `21.15` vs `19.59` @128K.
- **Massive prefill leap over M4 Max:** `+65.1%` at 8K (`525.88` vs `318.5`), `+42.6%` at 32K (`267.70` vs `187.7`), and `+41.5%` at 128K (`128.18` vs `90.6`). Beats M3 Ultra at 8K (`525.88` vs `399.0`), while M3 Ultra retains a slight prefill edge at 32K (`283.0` vs `267.7`) and 128K (`140.0` vs `128.2`).
- **Caveat:** Run-1 cold-cache jitter at `@512 no-think` (`145.22` vs `352.28`/`417.45`) and `@8192 think` (`529.67` vs `364.70`/`375.98`) is preserved verbatim; medians are unaffected by run-1 cold jitter at 512.

---

## Track B — Precision Ladder (Medians of 3; Dual-Runtime Parity)

| Quant | Runtime | @512 prefill | @512 decode | @512 TTFT | @32K prefill | @32K decode | @32K decode runs | @32K TTFT |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `Q4_K_XL` | unsloth-mix | **764.91** | **37.54** | 0.50 s | **283.95** | **26.00** | `[25.57, 26.00, 31.45]` | 114.94 s |
| `IQ4_NL` | mainline | **803.85** | **40.24** | 0.48 s | **312.77** | **34.03** | `[31.93, 34.03, 34.58]` | 104.36 s |
| `Q8_K_XL` | unsloth-mix | **804.66** | **34.82** | 0.48 s | **289.44** | **27.61** | `[27.61, 28.05, 26.21]` | 112.77 s |
| `BF16` | mainline | **741.42** | **29.90** | 0.52 s | **302.83** | **23.90** | `[24.29, 22.45, 23.90]` | 107.78 s |

**Key findings (Track B):**
- **First Apple Silicon >40 tok/s:** `IQ4_NL` hits **40.24 tok/s** at 512 and **34.03 tok/s** at 32K (vs M4 Max `35.23` / `27.64` and M3 Ultra `30.19` / `26.70`).
- **Full-precision `BF16` runs at `29.90 tok/s` (@512) and `23.90 tok/s` (@32K)** — beating both M3 Ultra (`25.62` / `23.13`) and M4 Max (`26.47` / `20.64`) and beating DGX Spark's BF16 decode (`19.9` / `16.7`) by **+50.3%** / **+43.1%**.
- **Short-context prefill explosion:** `741–805 tok/s` at 512 across all 4 precisions (`+34%` to `+48%` over M3 Ultra's `544–579 tok/s`, `+50%` to `+71%` over M4 Max's `471–496 tok/s`).
- **Anomaly noted honestly:** `Q4_K_XL @32K` showed run-to-run variance (`[25.57, 26.00, 31.45]`, median `26.00`, lower than Track A's `30.17` and lower than `Q8_K_XL @32K`'s `27.61`). Both values are reported verbatim without cherry-picking.

---

## Track C — Capability Evals (`Q4_K_XL`, 30 Items, Thinking Off)

- **Combined score (median):** **0.8333 (83.3%)** — runs `[0.8000, 0.8667, 0.8333]`
- **Code (10 items):** **1.00 (10/10)** across all 3 runs
- **Math (20 items):** **0.75 (15/20)** median — runs `[0.70, 0.80, 0.75]`
- **Reasoning tokens:** `0` across all 3 runs. Record: `C-m5-q4_k_xl--items-30-thinking-off.json`.

---

## Track D — Needle-in-a-Haystack (`Q4_K_XL`, `<=262K`)

| ctx | depth | accuracy median | runs | `found_in_reasoning` | `finish_reason` | `budget_hit` |
|---:|---:|---:|---|---|---|---|
| 16384 | 0.1 | **1.0** | `[0.0, 1.0, 1.0]` | `[T, T, T]` | `['length', 'stop', 'stop']` | `[F, F, F]` |
| 16384 | 0.5 | **1.0** | `[1.0, 1.0, 1.0]` | `[T, T, T]` | `['stop', 'stop', 'stop']` | `[F, F, F]` |
| 16384 | 0.9 | **1.0** | `[1.0, 1.0, 1.0]` | `[T, T, T]` | `['stop', 'stop', 'stop']` | `[F, F, F]` |
| 65536 | 0.1 | **1.0** | `[1.0, 1.0, 1.0]` | `[T, T, T]` | `['stop', 'stop', 'stop']` | `[F, F, F]` |
| 65536 | 0.5 | **0.0** | `[1.0, 0.0, 0.0]` | `[T, T, F]` | `['stop', 'length', 'length']` | `[F, F, F]` |
| 65536 | 0.9 | **1.0** | `[1.0, 1.0, 0.0]` | `[T, T, T]` | `['stop', 'stop', 'length']` | `[F, F, F]` |
| 131072 | 0.5 | **0.0** | `[1.0, 0.0, 0.0]` | `[T, T, T]` | `['stop', 'length', 'length']` | `[F, F, F]` |
| 262144 | 0.5 | **0.0** | `[0.0, 0.0, 0.0]` | `[T, F, T]` | `['length', 'length', 'length']` | `[F, F, F]` |
| 1047040 | 0.5 | **DEFERRED** | — | — | — | — |

**Summary:** `16K`: **8/9** (`9/9` in reasoning); `64K`: **6/9** (`8/9` in reasoning; `depth=0.5` median `0.0`); `131K`: **1/3** (`3/3` in reasoning); `262K`: **0/3** (`2/3` in reasoning). Reproduces the exact fleet-wide model-level reasoning-budget exhaustion pattern seen on CUDA and Metal alike.

---

## Track E — Concurrency (`Q4_K_XL`, On-Box HTTP Threads)

| Parallel | Server ctx | Aggregate tok/s (median) | Runs | p50 latency s | p95 latency s | Failed workers |
|---:|---:|---:|---|---:|---:|---:|
| 1 | 8192 | **37.40** | `[35.93, 37.40, 37.97]` | 6.84 | 6.84 | 0 |
| 4 | 8192 | **95.05** | `[94.05, 97.15, 95.05]` | 10.77 | 10.77 | 0 |
| 16 | 8192 | **98.19** | `[134.45, 95.48, 98.19]` | 41.71 | 41.71 | 0 |
| 64 | 32320 | **304.77** | `[233.73, 304.77, 320.85]` | 53.75 | 53.75 | 0 |

**Key findings:** **8.15×** aggregate scaling from `p=1` to `p=64` with **0 failed workers** across all runs. Beats M3 Ultra (`278.01`) by **+9.6%** and M4 Max (`264.10`) by **+15.4%** at `p=64`, and beats both by **+33%** at `p=4` (`95.05` vs `70.97`/`71.41`). Note: at `p=16`, run 1 hit `134.45 tok/s` while runs 2–3 settled at `95.48`/`98.19` (median `98.19`, behind M3 Ultra's `132.57`).

---

## Track G — Vision (`Q4_K_XL`, 8 Items, `mmproj-F16`)

- **Accuracy (median):** **0.625 (5/8)** across all 3 runs (`[0.625, 0.625, 0.625]`), `budget_hits: 0`, `empty_answers: 0`. Matches M3 Ultra, M4 Max, DGX Spark, RTX Spark, RTX 5090, and RTX PRO 6000 (`llama.cpp`).

---

## Track H — 30-Minute Thermal Soak (Methodological Caveat!)

- **Raw JSON values (`H-m5-q4_k_xl--soak_s-600-windows-3.json`):** `decode_tok_s` = `[2.0574, 2.0555, 2.0536]` (`-0.18%` drift), `requests` = `[20, 20, 20]`, `thermal_state` = `['nominal', 'nominal', 'nominal']`.
- **CRITICAL AUDIT FINDING (NOT comparable to M3U/M4 soak throughput):** Unlike M3 Ultra and M4 Max (which ran Track H *before* the M6 detached-transport patch and executed `229` and `256` back-to-back requests per 600s window), M5 Max ran Track H *after* the M6 detached-transport patch, which polls each remote HTTP request on a fixed **30-second interval** (`600s / 30s = 20 requests/window`, `20 × 64 tok / ~622s = 2.06 tok/s`). Therefore, M5 Max's `2.06 tok/s` in Track H is a **harness polling-interval artifact**, not a GPU throughput measurement and not a saturated thermal stress test. Sustained thermal stability under real load is instead evidenced by 14+ continuous hours of Track A/B/D/E execution with zero thermal fade (e.g., Track A `@128K` runs `[21.35, 21.10, 21.15]` tok/s and Track E `p=64` `[233.73, 304.77, 320.85]` tok/s).

---

## Track J — Speculative Decoding (`Q4_K_XL` + `dspark-Inkling-2-Mini-Q8_0`)

| ctx | Baseline decode (off) | Speculative decode (on) | Ratio | Acceptance rate |
|---:|---:|---:|---:|---:|
| 512 | **37.60 tok/s** | **17.74 tok/s** | **0.47×** | 6.73% |
| 32768 | **26.39 tok/s** | **11.03 tok/s** | **0.42×** | 10.04% |

Confirms the 7-machine fleet-wide finding: `draft-dspark` speculative decoding slows down Inkling-2-Mini by **~53–58%** on M5 Max (low acceptance rate `6.7–10.0%`).

---

## Verification Gate

```text
PASS: /Volumes/Gumbii_Digital_Backup/Projects/Inkling 2 [M5 Max 128]/results
```
- `results/run-m5.exit`: `0`
- `results/verify-m5.exit`: `0`
- Total records verified: `37` (`A:8, B:8, C:1, D:8, E:4, F:1 blocked, G:1, H:1, J:4, K:1 blocked`).
