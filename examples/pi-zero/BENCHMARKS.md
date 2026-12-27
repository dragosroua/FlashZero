# FlashZero hardware results

These are single-run hardware observations with the FlashZero ARMv6 executable,
Liquid AI's LFM3-1.7B Q4_K_M GGUF, one CPU thread, a 128-token context, and
`The capital of France is` as the prompt. The model was mapped as a
1,040.82 MiB CPU buffer. FlashZero was developed from llama.cpp revision
`1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c`.

## Generation

| Board and run | Output token IDs | Total time | Peak sampled swap |
| --- | --- | ---: | ---: |
| Raspberry Pi 4, 4 GB, one token | `4741` | 18.95 s | Unrecorded |
| Original Raspberry Pi Zero, 512 MB, one token | `4741` | 149.99 s | 0 KiB |
| Original Raspberry Pi Zero, 512 MB, four tokens | `4741 20 309 278` | 314.82 s | 0 KiB |

The swap-free one-token Pi Zero run peaked at 329.8 MiB sampled RSS. The
four-token run spent 147.77 s on prompt evaluation and 54.55 s per subsequent
decode step. With swap enabled, an earlier one-token run took 165.43 s and
reached 58.5 MiB sampled process swap. These individual runs do not establish
a swap-related speedup.

## Fixed-token verification

After prompt prefill, each mode processed input IDs `4741 20 309`. Both
predicted `20 309 278` on both boards. Serial verification made three decode
calls. Batched verification made one.

| Board | Mode | Verification time | Process storage bytes read |
| --- | --- | ---: | ---: |
| Raspberry Pi 4 | Serial | 13.293211 s | 0 |
| Raspberry Pi 4 | Batched | 13.152445 s | 0 |
| Original Raspberry Pi Zero | Serial | 159.671714 s | 3,294,953,472 |
| Original Raspberry Pi Zero | Batched | 104.809019 s | 1,098,924,032 |

The Pi Zero read 66.6% fewer bytes and used 34.4% less verification time.
The reads correspond to approximately three model passes versus one. On the
Pi 4, both runs reported zero process storage reads and the timings differed
by about 1%.

The runs used serial first, followed by batched. Reverse-order repetition,
full-logit comparison on both boards, and end-to-end speculative generation
are pending. Storage-medium and thermal details were unrecorded.
