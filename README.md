<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/header-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/header-light.svg" />
  <img alt="Abraham Ledesma Márquez — AI &amp; Systems Engineer" src="./assets/header-dark.svg" width="100%" />
</picture>

Córdoba, Spain &nbsp;·&nbsp; [LinkedIn](https://www.linkedin.com/in/abrahamledesmamarquez) &nbsp;·&nbsp; [X / Twitter](https://x.com/abrahamcete_) &nbsp;·&nbsp; [TensorFold (84 PRs)](https://github.com/ashhart/TensorFold/pulls?q=is%3Apr+author%3AAbrahamCete) &nbsp;·&nbsp; [Reforma Digital](https://github.com/samuelcorsan/reforma-digital)

### Selected Work

| Area | Focus | Receipts |
| :--- | :--- | :--- |
| **[TensorFold (HIP)](https://github.com/ashhart/TensorFold)** | Flash Next exact FP32 indexer, TFQ6 MoE INT8 WMMA prefill, tree-speculative DFlash2, Inkling 2 Mini port on `gfx1151`. | `84 merged PRs`<br />`0-bit exact` |
| **Formal Math (Lean 4)** | Kernel-verified proofs for [Erdős #195](https://github.com/AbrahamCete/erdos-195-lean), [#749](https://github.com/AbrahamCete/erdos-749-lean) (323 modules / 4,990 decls), [#837](https://github.com/AbrahamCete/erdos-837-lean), and [#901](https://github.com/AbrahamCete/erdos-901-lean). | Featured on [Erdős Problem a Day](https://erdosproblemaday.com/day/837-three-graph-non-jumps-below-four-ninths-lean-checked) |
| **[Reforma Digital (Go)](https://github.com/samuelcorsan/reforma-digital)** | Standalone zero-dependency Go CLIs and read-only stdio MCP servers for Spain's public open datasets. | `40 Go CLIs`<br />`MCP stdio` |
| **AI Systems & Agents** | AI Manager (AWS SAA). Local-first multi-agent orchestration, persistent memory, and native CLI-first tooling. | `HIP` `Zig` `Go`<br />`Blood` `Rust` |

<details>
<summary><strong>TensorFold receipts — highlights, in-review &amp; all 84 landed pull requests</strong></summary>

<br />

### Highlights

- **[#8057](https://github.com/ashhart/TensorFold/pull/8057) (carried via [#10217](https://github.com/ashhart/TensorFold/pull/10217)) and [#7903](https://github.com/ashhart/TensorFold/pull/7903): exact FP32 Flash Next indexer scores and striped selection on gfx1151 (`1.4.3`, `1.4.6`).**
  - Transposes exact FP32 score loads (`#7903`), then widens workgroups to 64 pooled keys with 8-lane local XOR-16/8 plus DPP XOR-4/2/1 folds and contiguous striped `tf_fn_idx_select` (`#8057`/`#10217`). Standalone `#8057` cuts 261K TTFT by `-31.45 s` (`-13.86%`) on Qwen4-35B-A3B TFQ-Ultra 4.50bpw and `-31.42 s` (`-14.38%`) on Swift-Qwen4-35B-A3B MLX-4bit, with `+2.6%` to `+5.2%` faster decode and 0-bit exact output parity.
- **[#7433](https://github.com/ashhart/TensorFold/pull/7433), [#7434](https://github.com/ashhart/TensorFold/pull/7434), [#7550](https://github.com/ashhart/TensorFold/pull/7550): tree-speculative DFlash2 verification and `m=5..8` decode cliff on HIP Flash Next (`1.4.3`).**
  - Adds `affine_dot2_stream R=8 CB=2`, `dense dot2_dec4`, and `TFQ6 MoE BM8` for `rows >= 5` (`#7433`, cutting `rows=5..8` forward latency by `-6.4` to `-6.7 ms` per round), lossless tree-speculative DFlash2 verification and non-prefix keep (`#7434`, reaching `113.25 tok/s` on `fib-raw`, `+20.5%` vs linear DFlash2, `2.42x` vs plain), and shortlist `lm_head`, top-k tail merge, and frame graph capture (`#7550`), all 0-bit exact.
- **[#7439](https://github.com/ashhart/TensorFold/pull/7439), [#7454](https://github.com/ashhart/TensorFold/pull/7454), [#7885](https://github.com/ashhart/TensorFold/pull/7885), [#8056](https://github.com/ashhart/TensorFold/pull/8056) and [#7456](https://github.com/ashhart/TensorFold/pull/7456), [#7603](https://github.com/ashhart/TensorFold/pull/7603), [#7884](https://github.com/ashhart/TensorFold/pull/7884): 0-bit exact TFQ6 MoE INT8 WMMA prefill and LDS-overlapped A8 decode on gfx1151 (`1.4.3`, `1.4.6`).**
  - Adds 0-bit exact INT8 WMMA prefill (`#7439`), fused A8 pre-quantization with 2x8 wave tiling (`#7454`), vectorized activation staging (`#7885`, `-4.05 s` 128K TTFT), and two-panel weight reuse (`#8056`, `-2.52 s` at 128K and `-5.14 s` at 261K TTFT); on decode, unifies gate+up (`#7456`), coalesces weights through LDS (`#7603`), and overlaps loads with LDS gathers (`#7884`, `+7.3%` to `+8.5%` 128K decode), all with identical token and logit hashes.
- **[#7883](https://github.com/ashhart/TensorFold/pull/7883), [#7892](https://github.com/ashhart/TensorFold/pull/7892), [#8058](https://github.com/ashhart/TensorFold/pull/8058) (carried via [#10287](https://github.com/ashhart/TensorFold/pull/10287)), [#8039](https://github.com/ashhart/TensorFold/pull/8039): long-context Qwen4 prefill tiles, DeltaNet LDS bank interleaving, and bit-exact GDN determinism (`1.4.6`, `1.4.9`).**
  - Restores reciprocal-first GDN SiLU rounding across Flash Next windows so DFlash2 stays bit-exact (`#8039`), pairs gfx1151 affine WMMA prefill row tiles (`#8058`/`#10287`, `-2.40 s` 128K and `-4.82 s` 261K Swift TTFT), splits narrow 8-bit prefill tiles across 16 waves (`#7892`, `-1.83 s` 128K Ultra TTFT), and interleaves DeltaNet prompt panels across LDS banks (`#7883`, `-4.16 s` 128K Ultra TTFT).
- **[#7016](https://github.com/ashhart/TensorFold/pull/7016): shared HIP DFlash2 drafter via `hip_serve` wired onto Flash Next / Qwen4 (`1.4.2`).**
  - Moves the DFlash2 drafter out of `qwen3_5` into `hip_serve` with causal mask support and HIP-graph-safe tap rings so `--drafter` serves Qwen4-35B-A3B on HIP with 0-bit exact output parity.
- **[#6626](https://github.com/ashhart/TensorFold/pull/6626), [#6853](https://github.com/ashhart/TensorFold/pull/6853), [#7026](https://github.com/ashhart/TensorFold/pull/7026), [#7146](https://github.com/ashhart/TensorFold/pull/7146): wave32 TFQ v6 A8 Hadamard MoE kernels and Qwen4 serving on Flash Next (`1.4.0` to `1.4.1`).**
  - Adds A16/A8 Hadamard wave32 MoE kernels under a byte-exact contract (`#6626`), burst-loaded tiles and rate-9 decode specialization (`#6853`), BM4 2-block staging raising `gu_a8` occupancy to 2 WGs/CU (`200 -> 178` VGPRs, `-44%` LDS, `-38.6%` instructions, `#7026`), and single-rank Qwen4 TFQ v6 sidecar MoE + raw BF16 PLE serving (`#7146`).
- **[#6303](https://github.com/ashhart/TensorFold/pull/6303), [#7134](https://github.com/ashhart/TensorFold/pull/7134), [#7145](https://github.com/ashhart/TensorFold/pull/7145): Qwen4-35B-A3B checkpoint formats on HIP Flash Next (`1.4.1`).**
  - Admits `mlx-q4g64` (`#6303`), HuggingFace `model.language_model` BF16 dense + host-LUT FP8 PLE (`#7134`), and routed ModelOpt NVFP4 experts (`#7145`) with wave32 contracts.
- **[#4993](https://github.com/ashhart/TensorFold/pull/4993): a stream count whose rounds run over twice the load-time table gets its plain price in its first rounds (fixes [#3939](https://github.com/ashhart/TensorFold/issues/3939)).**
  - First drafted batches of four streams on Qwen3.6-35B-A3B run 24% faster at 32K, 47% faster at 64K, and 61% faster at 131K tokens of context, with the same tokens (1.3.9).
- **[#1694](https://github.com/ashhart/TensorFold/pull/1694): wide stream rounds reuse cached weights.**
  - Qwen3.8-27B serving is +31% faster at 8 streams and +47% at 16 on gfx1151, with the same tokens.
  - An independent run on RDNA2 (gfx1030) measured +11.6% at 8 streams.
- **[#1663](https://github.com/ashhart/TensorFold/pull/1663): the matrix-core prompt tile without selects and divisions.**
  - Cold prefill of Qwen3.8-27B is 32% faster at 2K and 24.5% faster at 64K (TensorFold 1.2.0).
- **[#1932](https://github.com/ashhart/TensorFold/pull/1932): the planned decode score.**
  - HIP decode is 7.5% to 18.9% faster at 32K and 64K context on Qwen3.6-35B-A3B and Qwen3.8-27B (1.2.2).
- **[#3508](https://github.com/ashhart/TensorFold/pull/3508): the planned decode walk scores head size 256 without element tests.**
  - Decode is 14% to 32% faster at 131K and 258K tokens of context on Qwen3.6-35B-A3B and Qwen3.8-27B, with the same bits (1.2.10).
- **[#4754](https://github.com/ashhart/TensorFold/pull/4754): a drafted decode round reads a stream's keys and values once, not once a row (with [#4673](https://github.com/ashhart/TensorFold/pull/4673)'s score half; fixes [#3811](https://github.com/ashhart/TensorFold/issues/3811)).**
  - With drafts on at 131K and 258K tokens of context, the score half decodes 1% to 5% faster and the values half another 2% to 6%, on Qwen3.6-35B-A3B and Qwen3.8-27B, with the same bits (1.3.5).
- **[#3728](https://github.com/ashhart/TensorFold/pull/3728): a lone stream's copy windows are priced from its own timed rounds.**
  - With drafts on, decode is 15% to 39% faster at 131K and 258K tokens of context on Qwen3.6-35B-A3B and Qwen3.8-27B, with the same tokens (fixes [#3390](https://github.com/ashhart/TensorFold/issues/3390); 1.3.0).
- **[#3273](https://github.com/ashhart/TensorFold/pull/3273): a plain prompt of 1 or 2 rows takes the 2-row K-parallel tile on gfx1151.**
  - A resumed prompt with 1 or 2 rows left reaches its first token 48% and 64% sooner on Qwen3.8-27B, and 18% and 27% sooner on Qwen3.6-35B-A3B (1.2.10).
- **[#2878](https://github.com/ashhart/TensorFold/pull/2878): the routed prompt tile takes K-parallel passes for experts of few rows.**
  - Cold prompts of 64 to 256 tokens on Qwen3.6-35B-A3B are 11% to 22% faster at one stream, with the same tokens (1.2.8).
- **[#3521](https://github.com/ashhart/TensorFold/pull/3521): a routed prompt plan keeps the shared expert whole, and gfx1151 takes the GEMM tile from 33 rows.**
  - Prompt passes of 33 to 63 rows on Qwen3.6-35B-A3B take 8% to 20% less time, with the same bytes (fixes [#3161](https://github.com/ashhart/TensorFold/issues/3161); 1.3.3).
- **[#4207](https://github.com/ashhart/TensorFold/pull/4207): Qwen prompts take the policy's 4,096-row prompt step on a lone RDNA 3.5 iGPU.**
  - On gfx1151 the cold first token of Qwen3.6-35B-A3B comes 9% to 18% sooner from 2K to 64K prompt tokens, with the same bytes (1.3.5).
- **[#1855](https://github.com/ashhart/TensorFold/pull/1855): narrowest stream columns.**
  - Qwen3.6-35B-A3B chat is about 18% faster with drafts on, and Qwen3.8-27B about 5% (1.2.2).
- **[#2455](https://github.com/ashhart/TensorFold/pull/2455): sampled streams draft with the graphed head chain.**
  - Sampled serving of Qwen3.6-35B-A3B with MTP drafts is 4.1% to 11.6% faster on gfx1151, with the same tokens.
- **[#2582](https://github.com/ashhart/TensorFold/pull/2582): @davidtai's prompt DeltaNet kernels from [#1667](https://github.com/ashhart/TensorFold/pull/1667), carried onto main with gfx1151 receipts.**
  - Prompts take 5-6% less time on Qwen3.8-27B and 6-10% less on Qwen3.6-35B-A3B, with the same bytes.
- **[#1830](https://github.com/ashhart/TensorFold/pull/1830): shared rounds timed at the served streams.**
  - Multi-stream drafting no longer drops into a slower mode (fixes #1695, 1.2.2).

### In review: Flash Next sparse attention and stream decode on HIP (gfx1151)

Two open PRs targeting long-context Qwen4-35B-A3B serving on `gfx1151` with 0-bit exact output parity and 0 scratch across `gfx1030`, `gfx1100`, `gfx1151`, and `gfx1201`:

- **[#7886](https://github.com/ashhart/TensorFold/pull/7886)**: overlaps Flash Next sparse K gathers ahead of the LDS reuse barrier, groups 4 neighboring parts per KV head for L2 reuse, and unrolls the 16-part `tf_fn_sparse_merge` (`-4.87` to `-5.15 s` 128K TTFT on Qwen4-35B-A3B TFQ-Ultra 4.50bpw, 0-bit exact).
- **[#7891](https://github.com/ashhart/TensorFold/pull/7891)**: specializes full `R4` and `R8` affine stream rounds on `gfx1151` (`+2.72%` 128K decode on equal-work Qwen4-35B-A3B + DFlash2 pairs, 0-bit exact).

### In progress: Inkling 2 Mini on HIP (gfx1151)

Porting Thinking Machines' Inkling 2 Mini (26.4B MoE, 5.4B active, 3-pass looped core) natively to TensorFold's HIP backend slice by slice under [#4265](https://github.com/ashhart/TensorFold/issues/4265) and [#4274](https://github.com/ashhart/TensorFold/issues/4274). Each operation has a named HIP baseline (`HIP-DOT-Q4` for dense/expert/unembed dots, `W32` orders for norms and loop gates), every faster kernel matches its baseline bit for bit, and every kernel follows the checkpoint's config or refuses by name.

- **All 12 kernel-contract slices merged on `main`**: attention ([#4633](https://github.com/ashhart/TensorFold/pull/4633), [#5499](https://github.com/ashhart/TensorFold/pull/5499)), `tiny-inkling2-mini` fixtures ([#5369](https://github.com/ashhart/TensorFold/pull/5369)), serve-flag refusals ([#5034](https://github.com/ashhart/TensorFold/pull/5034)), text weights loader ([#5031](https://github.com/ashhart/TensorFold/pull/5031)), loop kernels ([#5012](https://github.com/ashhart/TensorFold/pull/5012)), NVFP4/MXFP8 routed experts ([#4994](https://github.com/ashhart/TensorFold/pull/4994)), per-stream state and prompt snapshots ([#5728](https://github.com/ashhart/TensorFold/pull/5728)), dense projections ([#5797](https://github.com/ashhart/TensorFold/pull/5797)), logits ([#5800](https://github.com/ashhart/TensorFold/pull/5800)), short convolutions/rewind/router ([#5809](https://github.com/ashhart/TensorFold/pull/5809)), and embedding norm and attention residuals ([#5813](https://github.com/ashhart/TensorFold/pull/5813)).
- **Verified locally, queued next**: full forward pass, native `serve` lane adapter and prompt cache, byte-exact HIP Graph and kernel optimizations, DSpark speculative drafter, 23-layer BF16 vision tower, and 64K served receipt on gfx1151 (`43.6 tok/s` at 1 stream and `105.2 tok/s` aggregate at 4 streams in code with DSpark, bit-exact under `HIP-DOT-Q4`).

### Done: DFlash2 speculative decoding on HIP for Qwen3.8-27B and Qwen4

Six chained PRs on `qwen3_5` ([#2314](https://github.com/ashhart/TensorFold/pull/2314), [#2477](https://github.com/ashhart/TensorFold/pull/2477), [#2545](https://github.com/ashhart/TensorFold/pull/2545), [#2726](https://github.com/ashhart/TensorFold/pull/2726), [#3665](https://github.com/ashhart/TensorFold/pull/3665), [#3918](https://github.com/ashhart/TensorFold/pull/3918)) plus shared `hip_serve` drafter wiring onto Flash Next / Qwen4 ([#7016](https://github.com/ashhart/TensorFold/pull/7016), 1.4.2) and lossless tree-speculative verification with non-prefix keep ([#7434](https://github.com/ashhart/TensorFold/pull/7434), 1.4.3): at one stream and temperature 0, `serve` decodes Qwen3.8-27B 2.25x faster in code and 1.87x in chat (1.3.4), and Qwen4-35B-A3B TFQ-Ultra 4.50bpw up to 2.42x faster vs plain with tree verification (`1.4.3`), with the same tokens.

### Proposed in an issue, landed by the maintainer

- [#3765](https://github.com/ashhart/TensorFold/issues/3765): fetch-inactive on prompt attention's `v_permlane16`, which drops a copy the tile never needs; cold prompts are 1.5% to 2.7% faster at 131K to 261K tokens on both checkpoints, with the same bits. Landed as [#4080](https://github.com/ashhart/TensorFold/pull/4080), 1.3.2.
- [#4061](https://github.com/ashhart/TensorFold/issues/4061): a Qwen engine with no MTP head gets a plain price for its shared rounds; in a local prototype four streams with copies run 10% to 43% faster on Qwen3.8-27B at 8K to 131K tokens of context, and 12% to 42% faster from 32K on Qwen3.6-35B-A3B served without MTP drafts, with the same tokens. Landed as [#4312](https://github.com/ashhart/TensorFold/pull/4312), 1.3.3.

### All 84 landed pull requests (82 merged directly, 2 via author-preserving carry)

| PR | Change | Release |
|---|---|---|
| [#1542](https://github.com/ashhart/TensorFold/pull/1542) | opt-in `-Dhip-relax-branches` for gfx1100 under clang 21 | 1.2.0 |
| [#1648](https://github.com/ashhart/TensorFold/pull/1648) | banded prefill WMMA GEMM: row blocks share weights | 1.2.0 |
| [#1663](https://github.com/ashhart/TensorFold/pull/1663) | matrix tile inner loop free of selects and divisions | 1.2.0 |
| [#1685](https://github.com/ashhart/TensorFold/pull/1685) | prompt GEMMs write the activation type directly | 1.2.1 |
| [#1788](https://github.com/ashhart/TensorFold/pull/1788) | prompt attention keeps its probabilities in registers, 6 waves | 1.2.1 |
| [#1830](https://github.com/ashhart/TensorFold/pull/1830) | shared rounds timed at the served streams and row buckets | 1.2.2 |
| [#1855](https://github.com/ashhart/TensorFold/pull/1855) | narrowest stream columns at one- and two-row launches | 1.2.2 |
| [#1932](https://github.com/ashhart/TensorFold/pull/1932) | decode score: four keys a warp on long spans | 1.2.2 |
| [#1961](https://github.com/ashhart/TensorFold/pull/1961) | decode softmax stats and partial sums load sixteen ahead | 1.2.2 |
| [#2007](https://github.com/ashhart/TensorFold/pull/2007) | decode router reads the bf16 router rows the model holds | 1.2.3 |
| [#2099](https://github.com/ashhart/TensorFold/pull/2099) | prompt residual add and post-mixer norm in one launch | 1.2.3 |
| [#2117](https://github.com/ashhart/TensorFold/pull/2117) | prompt conv writes q, k and v to their own rows | 1.2.3 |
| [#1694](https://github.com/ashhart/TensorFold/pull/1694) | wide stream rounds reuse cached weights | 1.2.3 |
| [#2233](https://github.com/ashhart/TensorFold/pull/2233) | decode records re-derived with the release hipcc (HIP 7.16) | 1.2.3 |
| [#2247](https://github.com/ashhart/TensorFold/pull/2247) | decode tail issues a row's loads before its branches | 1.2.4 |
| [#2374](https://github.com/ashhart/TensorFold/pull/2374) | resumed == fresh checks start their fresh runs from nothing | 1.2.4 |
| [#2314](https://github.com/ashhart/TensorFold/pull/2314) | DFlash2 part 1: tap a drafter's layers into each stream's ring | 1.2.5 |
| [#2455](https://github.com/ashhart/TensorFold/pull/2455) | sampled streams draft with the graphed head chain | 1.2.5 |
| [#2477](https://github.com/ashhart/TensorFold/pull/2477) | DFlash2 part 2: drafter config and affine-4 weights | 1.2.5 |
| [#2652](https://github.com/ashhart/TensorFold/pull/2652) | shared rows timed with a token a row, lone windows on one token | 1.2.6 |
| [#2661](https://github.com/ashhart/TensorFold/pull/2661) | shared rows' token stride coprime to the vocabulary's span | 1.2.6 |
| [#2087](https://github.com/ashhart/TensorFold/pull/2087) | skewed-row matrix tile, three blocks a WGP on gfx1151 | 1.2.6 |
| [#2582](https://github.com/ashhart/TensorFold/pull/2582) | @davidtai's prompt DeltaNet kernels, carried with gfx1151 receipts | 1.2.6 |
| [#2674](https://github.com/ashhart/TensorFold/pull/2674) | CUDA's DFlash2 drafter config refuses a tap layer named twice | 1.2.6 |
| [#2545](https://github.com/ashhart/TensorFold/pull/2545) | DFlash2 part 3: drafter kernels, each with a planted control | 1.2.6 |
| [#2706](https://github.com/ashhart/TensorFold/pull/2706) | GPU test of Qwen3.8-Flash-Next's fused prompt prep through the layer, bit for bit | 1.2.7 |
| [#2726](https://github.com/ashhart/TensorFold/pull/2726) | DFlash2 part 4: the drafter's engine for the qwen3_5 target | 1.2.8 |
| [#2878](https://github.com/ashhart/TensorFold/pull/2878) | routed prompt tile takes K-parallel passes for experts of few rows | 1.2.8 |
| [#3273](https://github.com/ashhart/TensorFold/pull/3273) | a plain prompt of 1 or 2 rows takes the 2-row K-parallel tile on gfx1151 | 1.2.10 |
| [#3508](https://github.com/ashhart/TensorFold/pull/3508) | the planned decode walk scores head size 256 without element tests | 1.2.10 |
| [#3728](https://github.com/ashhart/TensorFold/pull/3728) | a lone stream's copy windows are priced from its own timed rounds | 1.3.0 |
| [#3521](https://github.com/ashhart/TensorFold/pull/3521) | a routed prompt plan keeps the shared expert whole; gfx1151 takes the GEMM tile from 33 rows | 1.3.3 |
| [#3665](https://github.com/ashhart/TensorFold/pull/3665) | DFlash2 part 5: `serve` runs Qwen3.8-27B with its DFlash2 drafter on HIP | 1.3.4 |
| [#3918](https://github.com/ashhart/TensorFold/pull/3918) | DFlash2 part 6: a drafted round's holds run only the rows their drafts need | 1.3.4 |
| [#4754](https://github.com/ashhart/TensorFold/pull/4754) | a drafted round's rows share one read of a stream's keys and values, with #4673's score half | 1.3.5 |
| [#4207](https://github.com/ashhart/TensorFold/pull/4207) | Qwen prompts take the policy's 4,096-row prompt step on a lone RDNA 3.5 iGPU | 1.3.5 |
| [#4633](https://github.com/ashhart/TensorFold/pull/4633) | Inkling 2 attention kernels for HIP, the first slice of Inkling 2 Mini on gfx1151 | 1.3.5 |
| [#5369](https://github.com/ashhart/TensorFold/pull/5369) | tiny-inkling2-mini config and model header fixtures, so kernels are checked at a second geometry | 1.3.8 |
| [#5034](https://github.com/ashhart/TensorFold/pull/5034) | Inkling 2 Mini's serve flags HIP cannot run are refused before any load | 1.3.8 |
| [#5031](https://github.com/ashhart/TensorFold/pull/5031) | Inkling 2 Mini's text weights load on one HIP rank, through CUDA's loader made generic | 1.3.8 |
| [#5012](https://github.com/ashhart/TensorFold/pull/5012) | Inkling 2 Mini's loop kernels (cross-pass message and message gate) at hidden 2,304 and 256 under named W32 baselines | 1.3.8 |
| [#4994](https://github.com/ashhart/TensorFold/pull/4994) | Inkling 2's routed experts (NVFP4 and MXFP8) under `HIP-DOT-Q4`, the HIP column's serial dot baseline | 1.3.8 |
| [#5499](https://github.com/ashhart/TensorFold/pull/5499) | Inkling 2's attention at each layer's relative-bias extent (128 and 256 beside Mini's 1,024) | 1.3.8 |
| [#5728](https://github.com/ashhart/TensorFold/pull/5728) | Inkling 2 Mini's per-stream state and byte-exact prompt snapshots on one HIP rank | 1.3.8 |
| [#5797](https://github.com/ashhart/TensorFold/pull/5797) | Inkling 2's dense bf16 projections under `HIP-DOT-Q4` and shared `inkling2_family` module | 1.3.8 |
| [#5192](https://github.com/ashhart/TensorFold/pull/5192) | HIP prompt attention tile: a row with only NaN scores gives NaN as float64 does (refs #1821) | 1.3.8 |
| [#5800](https://github.com/ashhart/TensorFold/pull/5800) | Inkling 2's logits under `HIP-DOT-Q4`, `HIP-SOFTCAP-Z`, and `HIP-TOP1` | 1.3.9 |
| [#4993](https://github.com/ashhart/TensorFold/pull/4993) | lanes: a stream count whose rounds run over twice the load-time table gets its plain price in its first rounds (fixes #3939) | 1.3.9 |
| [#5809](https://github.com/ashhart/TensorFold/pull/5809) | Inkling 2's short convolutions, conv-state rewind, and MoE router under named baselines | 1.3.9 |
| [#6626](https://github.com/ashhart/TensorFold/pull/6626) | wave32 TFQ v6 A16/A8 Hadamard MoE kernels and byte-exact kernel contract | 1.4.0 |
| [#6307](https://github.com/ashhart/TensorFold/pull/6307) | Flash Next group-8 sparse attention specialization (`sparse_lanes8`) | 1.4.0 |
| [#5813](https://github.com/ashhart/TensorFold/pull/5813) | Inkling 2's embedding norm and attention residuals under `HIP-RMS-W32`, `HIP-RETRIEVE-W32`, `HIP-NORM-W`, and `HIP-AR-SHARES` | 1.4.0 |
| [#6332](https://github.com/ashhart/TensorFold/pull/6332) | wave32 BF16 decode kernels (1 row and 2-4 rows) bit-equal to `dense_gemm_block` | 1.4.0 |
| [#6853](https://github.com/ashhart/TensorFold/pull/6853) | burst-load TFQ6 MoE tiles and specialize rate-9 decode | 1.4.0 |
| [#6972](https://github.com/ashhart/TensorFold/pull/6972) | bind lane threads via `hipSetDevice`, log HIP error names, and stop caching failed binds | 1.4.1 |
| [#6303](https://github.com/ashhart/TensorFold/pull/6303) | admit Qwen4-35B-A3B `mlx-q4g64` checkpoints on Flash Next | 1.4.1 |
| [#7026](https://github.com/ashhart/TensorFold/pull/7026) | raise TFQ6 MoE `gu_a8` occupancy to 2 WGs/CU with BM4 2-bc staging | 1.4.1 |
| [#7134](https://github.com/ashhart/TensorFold/pull/7134) | HF `model.language_model` prefix, stored BF16 dense projections, and host-LUT FP8 PLE on Flash Next | 1.4.1 |
| [#7146](https://github.com/ashhart/TensorFold/pull/7146) | wire Qwen4 TFQ v6 sidecar MoE and raw BF16 PLE serving on Flash Next | 1.4.1 |
| [#7128](https://github.com/ashhart/TensorFold/pull/7128) | specialize row count and widen prefetch in `tf_router_bf16` | 1.4.1 |
| [#7129](https://github.com/ashhart/TensorFold/pull/7129) | group `linear_attn` qkv+z when a/b are dense and keep RDNA3.5 8-bit CB=2 at `m<=4` | 1.4.1 |
| [#7145](https://github.com/ashhart/TensorFold/pull/7145) | routed ModelOpt NVFP4 experts for Flash Next with verified wave32 contracts | 1.4.1 |
| [#7016](https://github.com/ashhart/TensorFold/pull/7016) | share HIP DFlash2 drafter via `hip_serve` and wire `--drafter` on Flash Next / Qwen4 | 1.4.2 |
| [#7433](https://github.com/ashhart/TensorFold/pull/7433) | `R=8` stream, dense `m<=16` `dec4`, and `TFQ6 MoE BM8` for `rows>=5` | 1.4.3 |
| [#7439](https://github.com/ashhart/TensorFold/pull/7439) | 0-bit exact INT8 WMMA kernels for TFQ6 MoE prefill on gfx11/gfx12 | 1.4.3 |
| [#7446](https://github.com/ashhart/TensorFold/pull/7446) | share ring KV loads across GQA queries in `tf_draft_attn_partial` | 1.4.3 |
| [#7460](https://github.com/ashhart/TensorFold/pull/7460) | vectorize aligned bf16 Flash Next `hc_norm` and `hc_mix` | 1.4.3 |
| [#7454](https://github.com/ashhart/TensorFold/pull/7454) | fuse pre-quantized A8 and 2x8 WMMA wave tiling for TFQ6 MoE prefill | 1.4.3 |
| [#7456](https://github.com/ashhart/TensorFold/pull/7456) | unify TFQ6 MoE gate+up decode loop and trim down VGPR pressure | 1.4.3 |
| [#7434](https://github.com/ashhart/TensorFold/pull/7434) | tree-speculative DFlash2 verification and non-prefix keep on Flash Next | 1.4.3 |
| [#7566](https://github.com/ashhart/TensorFold/pull/7566) | single-group K=64 gfx11 WMMA prefill fast path for MLX `group=64` | 1.4.3 |
| [#7603](https://github.com/ashhart/TensorFold/pull/7603) | coalesce TFQ6 MoE A8 decode weights through LDS with overlapped prefetch | 1.4.3 |
| [#7550](https://github.com/ashhart/TensorFold/pull/7550) | Qwen4 DFlash2 shortlist `lm_head`, top-k tail merge, and frame graph capture | 1.4.3 |
| [#7556](https://github.com/ashhart/TensorFold/pull/7556) | reduce LDS and vectorize Flash Next `sparse_lanes` attention | 1.4.3 |
| [#7560](https://github.com/ashhart/TensorFold/pull/7560) | BF16 WMMA Flash Next indexer scores and 256K held-key select | 1.4.3 |
| [#7903](https://github.com/ashhart/TensorFold/pull/7903) | transpose exact Flash Next index scores on gfx1151 | 1.4.3 |
| [#7885](https://github.com/ashhart/TensorFold/pull/7885) | vectorize TFQ6 WMMA activation staging on gfx1151 | 1.4.3 |
| [#7884](https://github.com/ashhart/TensorFold/pull/7884) | overlap TFQ6 MoE A8 loads and gather from LDS | 1.4.3 |
| [#8039](https://github.com/ashhart/TensorFold/pull/8039) | match serial GDN rounding across Flash Next windows | 1.4.6 |
| [#8056](https://github.com/ashhart/TensorFold/pull/8056) | reuse TFQ6 WMMA weights across gfx1151 prompt panels | 1.4.6 |
| [#8057](https://github.com/ashhart/TensorFold/pull/8057) ([carry #10217](https://github.com/ashhart/TensorFold/pull/10217)) | tile exact Flash Next scores and stripe selection on gfx1151 | 1.4.6 |
| [#8058](https://github.com/ashhart/TensorFold/pull/8058) ([carry #10287](https://github.com/ashhart/TensorFold/pull/10287)) | pair gfx1151 affine WMMA prefill row tiles | 1.4.6 |
| [#7892](https://github.com/ashhart/TensorFold/pull/7892) | split narrow 8-bit prefill tiles across 16 waves on gfx1151 | 1.4.9 |
| [#7883](https://github.com/ashhart/TensorFold/pull/7883) | interleave DeltaNet prompt panels across LDS banks | 1.4.9 |

</details>

<details>
<summary><strong>Reforma Digital — all 40 zero-dependency Go CLIs for Spanish public open data</strong></summary>

<br />

| CLI | Scope |
| :--- | :--- |
| [`aena-cli`](https://github.com/AbrahamCete/aena-cli) | Zero-dependency Go CLI and read-only stdio MCP server for Spain's AENA Infovuelos (50 airports, live departures/arrivals, flight lookup & delay snapshots) |
| [`aesan-cli`](https://github.com/AbrahamCete/aesan-cli) | Zero-dependency Go CLI and read-only MCP server for Spain's AESAN official national food registries (RGSEAA, supplements, mineral waters) |
| [`banda-ancha-cli`](https://github.com/AbrahamCete/banda-ancha-cli) | CLI and read-only MCP server for Spain's official municipal broadband and 4G/5G coverage (SETELECO) |
| [`bibliotecas-cli`](https://github.com/AbrahamCete/bibliotecas-cli) | Zero-dependency Go CLI and read-only MCP server for Spain's Ministry of Culture National Directory of Libraries (DIMBE) |
| [`bicis-cli`](https://github.com/AbrahamCete/bicis-cli) | Zero-dependency Go CLI and read-only stdio MCP server for Spain's 25 public bike-sharing systems (GBFS v2.3/v3.0) |
| [`calidad-aire-cli`](https://github.com/AbrahamCete/calidad-aire-cli) | Zero-dependency Go CLI & read-only MCP server for Spain MITECO National Air Quality Network (775 stations, live WFS hourly NO2/O3/PM10/PM2.5/SO2) |
| [`caminos-naturales-cli`](https://github.com/AbrahamCete/caminos-naturales-cli) | Zero-dependency Go CLI and read-only MCP server for Spain's MAPA National Network of Natural Trails (Caminos Naturales) OGC API |
| [`cis-cli`](https://github.com/AbrahamCete/cis-cli) | Zero-dependency Go CLI and read-only MCP server for Spain's CIS Open Data catalogue (studies, questions, series, taxonomies) |
| [`cnmcdata-cli`](https://github.com/AbrahamCete/cnmcdata-cli) | Standalone zero-dependency Go CLI and read-only MCP server for Spain's CNMCData open data portal (CKAN) |
| [`comparador-energia-cli`](https://github.com/AbrahamCete/comparador-energia-cli) | Zero-dependency Go CLI and read-only stdio MCP server for Spain's CNMC Energy Offers Comparator |
| [`correos-cli`](https://github.com/AbrahamCete/correos-cli) | JSON-first Go CLI and read-only stdio MCP server for public Correos and Correos Express tracking in Spain (zero external dependencies) |
| [`digital-csic-cli`](https://github.com/AbrahamCete/digital-csic-cli) | Zero-dependency Go CLI and read-only stdio MCP server for Spain's Digital.CSIC open-science repository |
| [`dir3-cli`](https://github.com/AbrahamCete/dir3-cli) | Zero-dependency Go CLI and read-only MCP server for Spain's PAE DIR3 Common Directory of Organic Units and SIR Registration Offices |
| [`dop-igp-cli`](https://github.com/AbrahamCete/dop-igp-cli) | Zero-dependency Go CLI and read-only MCP server for Spain's Protected Designations of Origin (DOP/IGP/IG) via EU eAmbrosia |
| [`embalses-cli`](https://github.com/AbrahamCete/embalses-cli) | Zero-dependency Go CLI and read-only stdio MCP server for Spain's MITECO Boletín Hidrológico Nacional (water reserves, GWh, history & drought comparisons) |
| [`enaire-drones-cli`](https://github.com/AbrahamCete/enaire-drones-cli) | Zero-dependency Go CLI & read-only MCP server for Spain ENAIRE Drones (UAS zones, NOTAMs, avisos, restricted airspace) |
| [`exteriores-cli`](https://github.com/AbrahamCete/exteriores-cli) | Zero-dependency Go CLI and read-only MCP server for Spain's MAEC travel advice and worldwide embassies/consulates directory |
| [`huella-carbono-cli`](https://github.com/AbrahamCete/huella-carbono-cli) | Zero-dependency Go CLI and read-only MCP server for Spain's MITECO/OECC national carbon footprint, absorption projects, and offsets registry |
| [`idee-cli`](https://github.com/AbrahamCete/idee-cli) | Zero-dependency Go CLI and read-only MCP server for Spain's IGN/IDEE OGC API Processes and transport/hydrography Features |
| [`igme-cli`](https://github.com/AbrahamCete/igme-cli) | Standalone zero-dependency Go CLI and read-only MCP server for Spain's IGME-CSIC geological and mining databases (ArcGIS MapServer) |
| [`ign-geodesia-cli`](https://github.com/AbrahamCete/ign-geodesia-cli) | Standalone zero-dependency Go CLI and read-only MCP server for Spain's IGN geodetic networks (OGC API Features) and NGBE toponyms |
| [`indicadores-sns-cli`](https://github.com/AbrahamCete/indicadores-sns-cli) | CLI and read-only MCP server for Spain's SNS waiting lists and 186 key health indicators (INCLASNS) |
| [`inundabilidad-cli`](https://github.com/AbrahamCete/inundabilidad-cli) | Zero-dependency Go CLI and read-only stdio MCP server for Spain's MITECO SNCZI flood zones, DPMT and bathing waters |
| [`montes-cli`](https://github.com/AbrahamCete/montes-cli) | Zero-dependency Go CLI and read-only MCP server for Spain's IEPNB public-utility forests, drove roads, wetlands, and IFN4 inventory |
| [`movilidad-cli`](https://github.com/AbrahamCete/movilidad-cli) | Zero-dependency Go CLI and read-only MCP server for Spain's MITMA Open Data mobility statistics and municipal stays |
| [`natura2000-cli`](https://github.com/AbrahamCete/natura2000-cli) | Standalone zero-dependency Go CLI and read-only MCP server for Spain's Red Natura 2000 and ENP protected areas (IEPNB/MITECO WFS) |
| [`oepm-cli`](https://github.com/AbrahamCete/oepm-cli) | Standalone zero-dependency Go CLI and read-only MCP server for Spain's OEPM BOPI patents, trademarks, and industrial designs open-data API |
| [`portus-cli`](https://github.com/AbrahamCete/portus-cli) | Zero-dependency Go CLI and read-only stdio MCP server for Puertos del Estado (Portus / SIMO) coastal sea state, tides, wave forecasts, and buoys in Spain |
| [`prtr-cli`](https://github.com/AbrahamCete/prtr-cli) | Zero-dependency Go CLI and read-only MCP server for Spain's MITECO PRTR-Espana industrial emissions and waste registry |
| [`qedu-cli`](https://github.com/AbrahamCete/qedu-cli) | Zero-dependency Go CLI & read-only MCP server for Spain QEDU university degrees, cutoff grades, and labor insertion statistics |
| [`reec-cli`](https://github.com/AbrahamCete/reec-cli) | Standalone zero-dependency Go CLI and read-only MCP server for Spain's official Clinical Trials Registry — REec (AEMPS) |
| [`reve-cli`](https://github.com/AbrahamCete/reve-cli) | JSON-first Go CLI and read-only stdio MCP server for Spain's official REVE EV charging network (mapareve.es / MITECO, zero external dependencies) |
| [`rtve-cli`](https://github.com/AbrahamCete/rtve-cli) | Zero-dependency Go CLI & read-only MCP server for Spain RTVE public catalog, programs, news, channels, and multilingual WebVTT subtitles |
| [`sanidad-centros-cli`](https://github.com/AbrahamCete/sanidad-centros-cli) | Standalone zero-dependency Go CLI and read-only MCP server for Spain's official Ministry of Health national healthcare directories (CNH hospitals, SIAP primary care, DUE emergency care) |
| [`seguridad-social-cli`](https://github.com/AbrahamCete/seguridad-social-cli) | CLI and read-only MCP server for Spain's Social Security statistics (affiliates, sectors, contributory pensions) |
| [`senado-cli`](https://github.com/AbrahamCete/senado-cli) | Standalone zero-dependency Go CLI and read-only MCP server for Senado de España Open Data XML |
| [`sepe-cli`](https://github.com/AbrahamCete/sepe-cli) | Standalone zero-dependency Go CLI and read-only MCP server for Spain's SEPE Open Data municipal unemployment, contracts, and benefits CSV datasets (CC-BY 4.0) |
| [`sigpac-cli`](https://github.com/AbrahamCete/sigpac-cli) | Zero-dependency Go CLI and read-only stdio MCP server for Spain's FEGA/MAPA SIGPAC OGC API Features |
| [`sismo-cli`](https://github.com/AbrahamCete/sismo-cli) | Zero-dependency Go CLI & read-only MCP server for Spain IGN Sismologia (earthquakes in Spain, Canary Islands, Antarctica, GeoRSS) |
| [`transparencia-cli`](https://github.com/AbrahamCete/transparencia-cli) | CLI and read-only MCP server for Spain's Transparency Portal (active publicity and AGE RPT job catalogue) |

</details>
