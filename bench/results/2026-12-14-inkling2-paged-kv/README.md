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
