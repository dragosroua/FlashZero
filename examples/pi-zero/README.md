# FlashZero

FlashZero uses llama.cpp's CPU backend and demand-paged GGUF mappings on the original Raspberry Pi Zero. The standalone `llama-pi-zero` program prints one greedy token ID per line, including an end-of-generation token if reached. Native llama.cpp logs and timings go to stderr.

The runner uses one CPU thread, a 128-token default context and prompt microbatches of eight. It enables `LLAMA_OOC=1`, which disables eager mmap prefetch while allowing normal kernel read-ahead. The runner explicitly selects mmap and disables extra weight buffer types used for repacking.

## Mac smoke test

From the FlashZero checkout, build with CMake and Ninja. Use a decoder-only GGUF that is already on your Mac.

```sh
cmake -S . -B build-flashzero-host -G Ninja -C cmake/pi-zero-cache.cmake
cmake --build build-flashzero-host --target llama-pi-zero -j 4
./build-flashzero-host/bin/llama-pi-zero /path/to/model.gguf 'The capital of France is' 1
```

With the cached LiquidAI LFM3-1.7B Q8_0 snapshot `cd0c74c575b5c416f3011b5b4c298077f26ca8c2`, the smoke test printed token ID `4741`. The loader logged `eager mmap prefetch disabled` and `CPU_Mapped model buffer size`. Use the same GGUF on both machines when comparing token IDs.

To set a larger context, append `--ctx-size N` after the output token limit
(or after the fixed input tokens in verification mode). For example:

```sh
./llama-pi-zero "$HOME/model/LFM3-1.7B-Q4_K_M.gguf" 'The capital of France is' 256 --ctx-size 512
```

The runner checks that the prompt and decode positions fit. Larger contexts
increase cache memory requirements, which matters on the 512 MB Pi Zero.

## ARMv6 build with Zig

From the checkout on the Mac, use Zig 0.17.1, CMake and Ninja to build a static Linux executable.

```sh
cmake -S . -B build-flashzero-zig -G Ninja -C cmake/pi-zero-cache.cmake -DCMAKE_TOOLCHAIN_FILE=cmake/pi-zero-zig-toolchain.cmake
cmake --build build-flashzero-zig --target llama-pi-zero -j 4
file build-flashzero-zig/bin/llama-pi-zero
llvm-readelf -h -A build-flashzero-zig/bin/llama-pi-zero
```

The ELF attributes should report ARMv6, VFPv2 and hard-float calling conventions. With SSH enabled on the Pi, replace `USER@HOST` with its login and address.

```sh
scp build-flashzero-zig/bin/llama-pi-zero USER@HOST:~/
ssh USER@HOST './llama-pi-zero --help'
```

## ARMv6 build with Dockcross

Run the following from the FlashZero checkout on a host with Docker. The image must provide a Linux ARMv6 hard-float compiler and sysroot. Match the sysroot's glibc requirements to the Pi's Raspberry Pi OS installation.

```sh
docker run --rm --platform linux/amd64 \
  -v "$PWD:/work" -w /work --entrypoint /bin/bash \
  dockcross/linux-armv6 -ec '
    cmake -S . -B build-pi-zero -G Ninja \
      -DCMAKE_TOOLCHAIN_FILE=/work/cmake/pi-zero-toolchain.cmake \
      -C cmake/pi-zero-cache.cmake
    cmake --build build-pi-zero --target llama-pi-zero -j 4
    "${CROSS_COMPILE}readelf" -h -A build-pi-zero/bin/llama-pi-zero
  '
```

Check for an ELF32 ARM executable with ARMv6 or ARMv6KZ attributes, VFP register arguments and no Advanced SIMD requirement. Copy the executable to the Pi and run `./llama-pi-zero --help` to check the actual runtime ABI.

## First-token experiment

Build a CPU reference on the host using the same checkout.

```sh
cmake -S . -B build-flashzero-host -G Ninja -C cmake/pi-zero-cache.cmake
cmake --build build-flashzero-host --target llama-pi-zero -j 4

./build-flashzero-host/bin/llama-pi-zero \
  LFM3-1.7B-QAD-Q4_0.gguf 'The capital of France is' 1 > host.tokens
```

On the Pi, use the same GGUF and prompt. A small decoder-only GGUF can serve as an initial hardware smoke test.

```sh
uname -m
getconf LONG_BIT
free -m
swapon --show
/usr/bin/time -v ./llama-pi-zero \
  LFM3-1.7B-QAD-Q4_0.gguf 'The capital of France is' 1 > pi.tokens 2> pi.log
```

Copy `pi.tokens` back to the host and run `diff -u host.tokens pi.tokens`. Check `pi.log` for the CPU-mapped model buffer, peak RSS and major page faults. To inspect physical reads and mapping residency while inference runs, use `/proc/PID/io` and `/proc/PID/smaps`. `VmSwap` in `/proc/PID/status` shows the process's swapped anonymous memory. Record these while the runner is active.

The first hardware milestone requires token agreement, file-backed weights and inference without anonymous-memory swap. Use the QAD Q4_0 model for the hardware measurement.

## Serial versus batched verification

Use the Q4_K_M baseline with the prompt and the first three generated IDs as
fixed inputs. Each ID predicts the next one, so the expected greedy outputs
are `20 309 278`. Each mode starts in a fresh process and measures verification
after prompt prefill.

```sh
for mode in serial batch; do
  ./llama-pi-zero LFM3-1.7B-Q4_K_M.gguf 'The capital of France is' \
    "--verify-$mode" 4741 20 309 > "$mode.f32" 2> "$mode.log" || break
  grep '^verification_' "$mode.log"
done
```

Compare the three greedy IDs, `verification_seconds`, and
`verification_read_bytes`. The latter is the change in Linux's per-process
storage read counter. The page cache can carry over between runs. Repeat in
reverse order with the same swap and storage settings to check whether the
result depends on run order.

The `.f32` files contain one native-endian float32 logit per vocabulary entry
for each input position, in order. To report the largest absolute difference
per position on the Pi or another little-endian machine:

```sh
python3 - <<'PY'
from array import array
from pathlib import Path

serial, batch = (array("f", Path(f"{mode}.f32").read_bytes()) for mode in ("serial", "batch"))
vocab = 128000
if len(serial) != len(batch) or len(serial) != 3 * vocab:
    raise SystemExit("Expected three complete rows of LFM3-1.7B logits per run.")
for row in range(3):
    start = row * vocab
    end = start + vocab
    delta = max(abs(a - b) for a, b in zip(serial[start:end], batch[start:end]))
    print(f"position {row + 1}: max absolute logit difference = {delta:.8g}")
PY
```
