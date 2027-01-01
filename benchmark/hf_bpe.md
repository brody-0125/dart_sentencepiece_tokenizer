# HF BPE measurements for #82

Run from the package root with the [pinned Gemma 4 file](https://huggingface.co/google/gemma-4-E4B-it/resolve/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c/tokenizer.json).
Its SHA-256 is `91d9cf86906f78e197021fda88214d448e5c120665d0243a8e776e046986c6bc`.

```sh
dart compile exe benchmark/hf_bpe_benchmark.dart -o bpe
./bpe tokenizer.json dartDefault
./bpe tokenizer.json huggingFace
```

## Original model

Medians of three fresh processes per mode, alternating order on Windows x64
with Dart 3.13.3 AOT. Peak RSS is the process high-water mark at the end of
loading. Snapshot size measures compact UTF-8 JSON.

| Mode | Load | Peak RSS | Snapshot | IDs for dfsonic |
| --- | ---: | ---: | ---: | --- |
| dartDefault | 872 ms | 249 MiB | 5.93 MiB | 213759 |
| huggingFace | 1218 ms | 275 MiB | 13.55 MiB | 3405, 60532 |

Load time varied from 868 to 1314 ms by default and 1210 to 1871 ms in HF
mode. Both modes include JSON parsing. Mobile startup and memory remain
unmeasured. Test the target device before switching large models to HF mode.

## Worker transfer experiment

The original model has added-token rules, so the parallel API processes it
sequentially. To exercise isolates, make a separate copy with only the
top-level `added_tokens` array replaced by `[]`. Run the following command
with binaries compiled before and after moving the config read outside
the isolate closure. Check that `uses_isolates` is true.

```sh
./bpe no-added-tokens.json huggingFace 2
```

The two runs per build used 1,000 short inputs including repeated strings.
Elapsed batch time includes worker initialization and model reconstruction.
Peak RSS includes the main process and both workers.

| Closure capture | Batch time | Peak RSS |
| --- | --- | --- |
| Full tokenizer and worker data | 3382, 3554 ms | 836, 818 MiB |
| Config and worker data | 1346, 1425 ms | 562, 563 MiB |

These synthetic batches measure transfer cost. For short inputs the serial
path was faster. The worker figures do not describe the original Gemma 4 file.
