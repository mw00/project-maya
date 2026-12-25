# Inkling 2 Small paged KV under live load

Measured December 14, 2026 on two RTX PRO 6000 Blackwell Workstation GPUs with Inkling 2 Small IQ2 XXS mix and engine commit `86fd130c`. The layer-local server had one active slot and a 1,048,576-token context limit. Full-attention FP8 KV used GPU page pools of 15.72 and 15.48 GiB, with a 24 GiB RAM spill budget. Greedy decode bursts were enabled with up to eight steps.

## Workload

The client used streamed OpenAI-compatible requests with temperature zero, reasoning disabled, and drafting disabled. It primed six distinct conversations at 63–66K tokens and a seventh at 131K tokens, then extended each with a 32-token suffix and requested 256 generated tokens. The same seven continuations ran serially and were then submitted together. A mixed run admitted a cold 24,864-token prefill before submitting six warm continuations. To fill the page pools, the client added independent 1,842-token conversations in groups of four and checked the source of each replayed prefix against the engine log.

The service completed 104 requests in 332 seconds, with a peak of one active request and six waiting. Time to first token was measured at the client. Aggregate output rate counts generated tokens over the elapsed time from the first submission to the last completion in the workload.

## Queueing and throughput

| Workload | Requests | First token p50 | First token p95 | Aggregate output |
| --- | ---: | ---: | ---: | ---: |
| Warm continuations, serial | 7 | 0.61 s | 0.62 s | 76.30 tok/s |
| Same warm continuations, submitted together | 7 | 10.60 s | 19.58 s | 76.33 tok/s |
| Warm continuations behind a cold prefill | 6 warm, 1 cold | 17.34 s warm | 24.82 s warm | 63.07 tok/s |

The warm rounds each reused 518,473 of 518,697 prompt tokens and produced identical replies. Median engine prefill for the 32-token suffix was about 597 ms, and median engine decode was 94.4 tok/s. The last warm request in the mixed run reached its first token after 25.65 s. The cold request took 5.87 s of engine prefill and 2.59 s of decode.

## Paging and memory

Whole-prefix VRAM remaps took 4–5 ms for the seven long conversations. The pressure run spilled seven parked entries, moving 7,689 MiB to RAM over the run. Two verified RAM replays reproduced the warm replies exactly.

| Reused prefix | Restore time | Client time to first token | Test condition |
| ---: | ---: | ---: | --- |
| 130,864 tokens | 303 ms | 0.92 s | Space already available in VRAM |
| 64,865 tokens | 573 ms | 1.18 s | Included a 444 ms spill of another session |

Cold first-token latency for the 130,864-token conversation was 35.67 s. The cold runs at 63–66K tokens took 15.04–16.29 s. The largest individual spill moved 2,218 MiB and took 877 ms.

Between 500 ms GPU samples, the minimum reported free VRAM was 1,032 MiB per card. GPU 0 peaked at 83 °C and GPU 1 at 66 °C. Neither GPU reported a thermal slowdown in those samples. The engine stayed up throughout the run.

## Sampled decode deployment check

A later paired replay on the same host compared engine `9a7539c5` with `5a9392be` using `IK2_PIPE_CAND=1` and `IK2_PIPE_ASYNC=1`. Both runs used four pipeline slots, 4 MiB KV pages, and a 1,048,576-token context limit per slot.

The client primed four independent 2,030-token conversations with a short code review prompt. It then submitted the same four cached continuations concurrently in each run. Each continuation added 32 prompt tokens and generated 128 output tokens at temperature 0.7, top-k 32, and top-p 0.95. Seeds 78891 through 78894 were paired by conversation.

| Build | Generated tokens | Batch wall time | Aggregate output |
| --- | ---: | ---: | ---: |
| Full-logit transfers and round-based synchronization | 512 | 5.817 s | 88.02 tok/s |
| Compact candidates and per-slot completion | 512 | 5.109 s | 100.21 tok/s |

All four sampled replies matched by SHA-256. The combined changes increased throughput by 13.85% in this single paired run.

## Mixed prefill with long cached writers

On December 15, 2026, the same two-card server ran three replays with engine `5a9392be`, compact candidates, per-slot decode completion, and four 1,048,576-token pipeline slots. The outer card owned CUDA device 0. Two sampled writers reused 127,022 tokens each and generated 2,048 tokens each. Once both writers were decoding, the client submitted an uncached 24,866-token prompt and requested 128 output tokens.

| Concurrent prefill pass | Decode budget | Cold prefill | Combined writer output | Longest writer stream gap |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 tokens | 0% | 10.411 s | 109.77 tok/s | 2.536 s |
| 4,096 tokens | 0% | 7.974 s | 117.01 tok/s | 3.817 s |
| 4,096 tokens | 5% | 8.462 s | 115.67 tok/s | 1.331 s |

Combined writer throughput uses the wall time from first writer submission through last writer completion. The longest gap is measured between content events at the client. The writers' p95 gaps were 36.61, 36.69, and 37.10 ms. All eight request outputs matched by SHA-256 across the three arms, and single-writer decode at 127K measured 88.0, 88.2, and 88.0 tok/s.

The service kept `IK2_PIPE_PREFILL_ROWS=4096` and `IK2_PAR_DECODE_PCT=5`. Compared with the 2,048-token control, that pair reduced mixed prefill time by 18.7% and increased combined writer throughput by 5.4%. These figures come from one replay per configuration.

A separate CUDA fixture used two warps per block in place of four for full-attention FP8 decode while preserving the same logical splits. It matched FP32 and FP16 output, streamed split results, and CUDA graph replay on both cards. At 131,072 tokens the combined kernel times rose from 204.19 to 205.62 µs on the inner card and from 203.81 to 208.10 µs on the outer card. The experiment was dropped.

## Cold prefill on two layer owners

A follow-up replay used a 167,067-token uncached request with two writers that reused 127,028 tokens each and generated 6,144 tokens each. Kilo was idle during the measurements. Both pass sizes allotted 5% of mixed prefill time to decode. All five request outputs matched by SHA-256.

| Mixed pass size | Cold prefill | Cold time to first token | Time until both writers finished | Longest writer gap | Writer gaps over 500 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 64.10 s | 64.83 s | 138.86 s | 1.95 s | 85 |
| 8,192 | 56.17 s | 56.24 s | 130.67 s | 3.21 s | 43 |
| 8,192 with shared FP8 KV tiles | 54.30 s | 54.36 s | 129.11 s | 3.03 s | 43 |

In separate isolated replays, overlapping consecutive chunks on the two layer owners reduced cold prefill at both lengths. Sharing each FP8 KV tile across two query heads reduced the 167K time by another 1.55 seconds. Each cold request started with zero cached tokens. The cold replies and cached follow-ups matched by SHA-256 in all arms.

| Prompt tokens | Control | Overlapping chunks | Overlapping chunks and shared FP8 KV tiles |
| ---: | ---: | ---: | ---: |
| 24,852 | 5.83 s | 5.40 s | 5.38 s |
| 167,050 | 47.92 s | 40.63 s | 39.08 s |

A CUDA event fixture with 512 queries, 48 query heads, eight KV heads and three key splits found bit-for-bit output agreement on both cards at 16,384, 65,536 and 131,072 preceding positions. At 131,072 positions the median attention time fell from 7.39 to 6.23 ms on one card and from 7.27 to 6.11 ms on the other. Additional tail shapes with 65 and 511 queries matched bit-for-bit. Each service timing above represents one replay per configuration.

## Packed values in full attention

An offline CUDA fixture ran the Inkling 2 Small one-token attention geometry of 48 query heads, eight KV heads, and 128 values per head. The prototype kept FP8 keys and the newest 8,192 value rows in FP8. Older values used E2M1 with one FP16 power-of-two scale per group of 32. The attention kernel unpacked the values into FP16 fragments in registers and reused the original softmax, MMA accumulation, and split reduction.

| Context | Inner GPU FP8 → packed | Outer GPU FP8 → packed |
| ---: | ---: | ---: |
| 24,864 | 24.85 → 27.53 µs | 25.16 → 27.97 µs |
| 65,536 | 77.71 → 48.95 µs | 77.84 → 49.65 µs |
| 131,072 | 204.57 → 157.99 µs | 201.36 → 159.05 µs |

At 131,072 tokens, storage for one full-attention layer fell from 256 to 203.5 MiB including scales. Packing the older rows once took 484–487 µs. Each timing is the median of interleaved CUDA event batches. The fused output matched the original kernel bit for bit when the reference read the same quantized values expanded into FP8. Against the original FP8 values, the synthetic fixture's attention output had 0.118 relative L2 error at 131,072 tokens.

Alternating two independent 65,536-token caches gave 107.77 → 87.20 µs on the inner GPU and 109.30 → 88.21 µs on the outer GPU. That replay increased the working set beyond one cache and retained a 19% reduction in attention latency.

This comparison includes scale storage and measures packing in addition to attention latency. The [Ozaki II study](https://arxiv.org/html/2609.37693v1#S8) discusses the effect of preprocessing and output passes on low-precision kernel end-to-end cost.

## Active checkpoint sharing and incremental reservation

The source writer began a 16,432-token prompt, then a second request extended that prompt while the first was decoding. Both requests carried a 1,015,000-token output limit, and their actual outputs were 752 and 149 tokens. The control reserved the full output allowance and ran one writer at a time. The candidate reserved prompts first and increased the reservations at physical page boundaries.

| Configuration | Peak writers | Second writer time to first token | Second writer cached prompt |
| --- | ---: | ---: | ---: |
| Parked checkpoint sharing, full output reservation | 1 | 8.126 s | 16,432 tokens |
| Active checkpoint sharing, incremental reservation | 2 | 0.432 s | 16,432 tokens |

The candidate returned the same two outputs by SHA-256. Its engine forked from the active 16,432-token checkpoint, sharing four complete 4 MiB pages per full-attention K or V tensor. A separate cold 20,218-token request generated 752 tokens and crossed its 20,480-token reservation boundary successfully.

## Long-context accuracy with quantized values

On December 15, the same host ran greedy Inkling 2 Small on a repository snapshot with a planted release manifest and a function that rounded its group count down. The prompt asked for the exact release code, a corrected integer ceiling expression, and the resulting count for 129 rows in groups of eight.

The private engine quantized older full-attention values to E2M1 with one power-of-two scale per group of 32, then expanded them into FP8 for the production attention kernels. Keys, sliding-window KV, and the latest 8,192 value rows stayed in FP8. During prefill, the engine aged rows against each pass's end position. The experiment retained the production FP8 allocations and measured answer quality. Packed-page storage and packed prefill latency still need end-to-end measurements.

| Prompt tokens | FP8 reference checks | Quantized-value checks |
| ---: | ---: | ---: |
| 130,888 | 3/3 | 3/3 |
| 523,976 | 3/3 | 3/3 |
| 1,047,920 | 3/3 | 3/3 |

Each row is one uncached paired prompt. Both runs at each size retrieved the correct release code, returned a correct ceiling expression, and gave 17 for the example. This experiment exercises one task template across three context lengths.
