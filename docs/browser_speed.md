# Browser speed test

Measured 14 December 2026, before any training, to choose the student's width.

**Result: width 16.** It is the largest width tested, and in fp16 on WebGPU it finishes 8 windows in 16.0 s, under the 20 s limit set in `reports/design.md`.

- **The weights are untrained.** This measures speed and numerical agreement, not segmentation quality.
- **Times exclude** loading the model, the first warm-up window, reading NIfTI files, blending windows and drawing. They include uploading each input and reading each output back.
- **One machine only.** MacBook Pro (Mac15,7), Apple M3 Pro with 12-core CPU and 18-core GPU, 18 GB RAM, macOS 27.2.1, Chrome 158.0.8127.108, on battery with Low Power Mode off. Other laptops may be much slower.

## Times

Each case is 8 windows of 1x4x128x128x128 after one warm-up. Where several totals are shown, each is a separate run in a fresh browser.

| Width | File | Backend | Load, ms | Warm-up, ms | Slowest window, ms | 8 windows, s | 20 s limit |
|---|---|---|---|---|---|---|---|
| 16 | fp16, 9.4 MB | WebGPU | 319 | 2123 | 2016 | **15.9 / 16.0 / 16.0** | Pass |
| 16 | fp16, 9.4 MB | WASM, 4 threads | 319 | 2411 | 2306 | 18.3 / 18.3 / 18.2 | Pass |
| 16 | fp16, 9.4 MB | WASM, 1 thread | 323 | 7667 | 7608 | 60.1 | Miss |
| 16 | fp32, 18.8 MB | WebGPU | 329 | 2947 | 2723 | 21.6 / 21.6 | Miss |
| 16 | fp32, 18.8 MB | WASM, 4 threads | 293 | 2399 | 2296 | 18.1 / 18.3 | Pass |
| 16 | fp32, 18.8 MB | WASM, 1 thread | 287 | 7763 | 7651 | 60.4 | Miss |
| 12 | fp16, 5.3 MB | WebGPU | 368 | 1077 | 963 | 7.6 / 7.5 | Pass |
| 12 | fp16, 5.3 MB | WASM, 4 threads | 305 | 1538 | 1498 | 11.5 / 11.4 | Pass |
| 12 | fp16, 5.3 MB | WASM, 1 thread | 332 | 4747 | 4607 | 36.6 | Miss |
| 12 | fp32, 10.6 MB | WebGPU | 325 | 1450 | 1262 | 9.9 / 9.8 | Pass |
| 12 | fp32, 10.6 MB | WASM, 4 threads | 263 | 1524 | 1426 | 11.4 / 11.4 | Pass |
| 12 | fp32, 10.6 MB | WASM, 1 thread | 323 | 4734 | 4614 | 36.8 (repeat, see below) | Miss |
| 8 | fp16, 2.4 MB | WebGPU | 284 | 424 | 353 | 2.7 / 2.7 | Pass |
| 8 | fp16, 2.4 MB | WASM, 4 threads | 285 | 862 | 803 | 6.2 / 6.3 | Pass |
| 8 | fp16, 2.4 MB | WASM, 1 thread | 299 | 2477 | 2394 | 18.8 | Pass |
| 8 | fp32, 4.7 MB | WebGPU | 283 | 551 | 444 | 3.4 / 3.4 | Pass |
| 8 | fp32, 4.7 MB | WASM, 4 threads | 260 | 861 | 793 | 6.1 / 6.2 | Pass |
| 8 | fp32, 4.7 MB | WASM, 1 thread | 248 | 2453 | 2364 | 18.8 | Pass |

Load and warm-up are from the first completed run. The slowest window is over all runs.

<details>
<summary>All eight window times, first completed run, ms</summary>

| Width | Precision | Backend | Windows 1 to 8 |
|---|---|---|---|
| 16 | fp16 | WebGPU | 2005, 1998, 1989, 1989, 1990, 1989, 1994, 1987 |
| 16 | fp16 | WASM, 4 | 2306, 2294, 2287, 2279, 2280, 2279, 2283, 2280 |
| 16 | fp16 | WASM, 1 | 7517, 7517, 7501, 7486, 7608, 7515, 7495, 7488 |
| 16 | fp32 | WebGPU | 2723, 2692, 2699, 2689, 2690, 2697, 2701, 2696 |
| 16 | fp32 | WASM, 4 | 2270, 2264, 2262, 2264, 2265, 2264, 2287, 2262 |
| 16 | fp32 | WASM, 1 | 7546, 7528, 7513, 7651, 7536, 7524, 7544, 7546 |
| 12 | fp16 | WebGPU | 963, 943, 943, 954, 946, 942, 938, 944 |
| 12 | fp16 | WASM, 4 | 1432, 1422, 1418, 1418, 1498, 1419, 1416, 1441 |
| 12 | fp16 | WASM, 1 | 4586, 4589, 4579, 4564, 4544, 4581, 4607, 4578 |
| 12 | fp32 | WebGPU | 1262, 1239, 1234, 1232, 1226, 1226, 1230, 1232 |
| 12 | fp32 | WASM, 4 | 1421, 1419, 1418, 1420, 1419, 1420, 1420, 1418 |
| 12 | fp32 | WASM, 1 | 4590, 4588, 4614, 4596, 4604, 4592, 4585, 4590 |
| 8 | fp16 | WebGPU | 342, 336, 333, 334, 335, 337, 334, 333 |
| 8 | fp16 | WASM, 4 | 778, 774, 771, 772, 770, 773, 770, 770 |
| 8 | fp16 | WASM, 1 | 2340, 2351, 2337, 2339, 2347, 2348, 2394, 2386 |
| 8 | fp32 | WebGPU | 439, 428, 427, 426, 429, 431, 429, 426 |
| 8 | fp32 | WASM, 4 | 767, 762, 761, 761, 761, 762, 760, 762 |
| 8 | fp32 | WASM, 1 | 2364, 2363, 2346, 2346, 2343, 2345, 2349, 2344 |

</details>

## Agreement with PyTorch, and memory

Maximum absolute difference in logits on one fixed random input, after the eighth window. The largest logits are 2.4 to 3.2.

| Width | Precision | Error, WebGPU | Error, WASM | Peak memory, WebGPU | Peak memory, WASM, 4 threads |
|---|---|---|---|---|---|
| 16 | fp16 | 1.5e-2 | 3.1e-3 | 1.28 GB | 1.01 GB |
| 16 | fp32 | 3.1e-6 | 2.8e-3 | 1.74 GB | 0.99 GB |
| 12 | fp16 | 1.2e-2 | 2.9e-3 | 1.22 GB | 1.05 GB |
| 12 | fp32 | 2.7e-6 | 2.3e-3 | 1.66 GB | 0.92 GB |
| 8 | fp16 | 1.3e-2 | 3.8e-3 | 1.15 GB | 0.87 GB |
| 8 | fp32 | 2.6e-6 | 2.6e-3 | 1.29 GB | 0.77 GB |

Every output was finite and non-zero apart from at most 624 of 6.3 million values in fp16. Why fp32 on WASM differs more than on WebGPU was not investigated.

Peak memory is the footprint of every process in the test browser, sampled about once a second, so short peaks may be missed. An empty browser uses about 0.35 GB of it.

## What was checked

- Runtime: `onnxruntime-web` 1.31.1. The single import `onnxruntime-web/webgpu` served both backends.
- WebGPU used the hardware adapter: vendor `apple`, architecture `metal-3`, not a fallback adapter, `shader-f16` available.
- ONNX Runtime's log placed all nodes on its WebGPU provider for all six files. None fell back to the CPU.
- WASM threads were active: the page was cross-origin isolated through COOP and COEP headers.

## Reliability

- The machine was already using 10.6 to 12.1 GB of swap. No completed run in the table coincided with more than 13 MB of new swap-outs, and repeated totals agree within 3%.
- The first attempt at width 12, fp32, WASM with 1 thread stalled after one window and was stopped at 600 s. About 1.2 GB was swapped in and 137 MB out meanwhile. The cause is unknown. The repeat ran normally and is the one shown.
- Single-thread WASM was otherwise run once per file.

## Consequences for the demo

- The margin at width 16 is 4 s on WebGPU and under 2 s on WASM. A slower laptop may miss 20 s.
- Without `shader-f16`, the fp32 file on WebGPU misses the limit here (21.6 s), while WASM with 4 threads passes.
- If the service worker that enables threads is blocked, width 16 takes about 60 s.
- 8 windows cover a brain box of up to 192 voxels per axis. A larger box needs at least 12 windows, about 24 s at width 16 in fp16 on WebGPU.
