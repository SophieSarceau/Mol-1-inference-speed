# Mol-1 inference speed

On one NVIDIA B200, this version of Molence Bio’s Mol-1 processed two samples in **113.32 s**, down from **204.22 s** with upstream Mol-1 using PyTorch triangle kernels (**1.80× end to end**). Counting only prediction and writing the structures and scores, the speedup was **1.32×**. Both versions used the same checkpoint and generated five candidates per sample. [Upstream Mol-1](https://github.com/molence/Mol-1)

## B200 benchmark

Each timed `mol pred` invocation processed the same two inputs. We ran each version twice, reversing the order for the second pair. Both used seed 42, 10 recycling cycles, 200 diffusion steps, the supplied MSAs and templates off. The first accelerated run took 121.21 s including kernel compilation. The second took 105.43 s with the cache warm.

| Time for both inputs | Upstream | Accelerated | Speedup |
| --- | ---: | ---: | ---: |
| Full CLI, including startup and preprocessing | 204.22 s | 113.32 s | **1.80×** |
| Prediction and output writing | 114.42 s | 86.68 s | **1.32×** |

The 734-token input benefited most. At 232 tokens the accelerated version took longer in both repeats. Times below are two-run means. Memory is peak PyTorch GPU allocation per input.

| Sample | Tokens | Upstream prediction + write | Accelerated prediction + write | Speedup | Peak GiB, upstream → accelerated |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 232 | 29.96 s | 35.42 s | 0.85× | 4.93 → 4.78 |
| 2 | 734 | 84.46 s | 51.27 s | 1.65× | 54.00 → 16.69 |

**What the comparison measures.** Upstream revision `e6e6486` selected PyTorch for both triangle operations because its environment lacked dependencies for the NVIDIA kernels. The accelerated run (`e8818d7`) restored cuEquivariance triangle attention and used patched FlashPairformer triangle multiplication alongside the Mol-1 code changes. The 1.80× figure measures that combination.

**Output check.** Both versions completed all four input/repeat cases, producing 20 ranked candidates each with zero failures. The top-ranked candidate matched in all four paired comparisons. After protein alignment, the top ligand poses differed from upstream by 0.05–0.26 Å RMSD. Some lower ranks changed on the short input. The two samples had no experimental structure labels.

## Run accelerated inference

From this checkout, install Mol-1 with Python 3.12 or 3.13 and fetch the reference data. The first prediction downloads the base checkpoint to `$MOL_ROOT_DIR/checkpoint/`.

```bash
python -m pip install -e ".[cuda]"  # use ".[cuda12]" for a CUDA 12 driver
export MOL_ROOT_DIR="$PWD/data"
bash scripts/database/download_mol_data.sh
```

Install the pinned FlashPairformer dependency with the channel-width patch before running the accelerated command. The patch supports Mol-1’s 320- and 448-channel layers. [FlashPairformer setup](docs/kernels.md#install-flashpairformer)

This runs the bundled 9fm7 example with the benchmark’s sampling budget and kernel choices. CIF structures and confidence scores are written under `output/9fm7/seed_42/predictions/`.

```bash
LAYERNORM_TYPE=torch mol pred -i examples/examples_with_template/example_9fm7.json -o ./output \
  --device cuda --seeds 42 --cycle 10 --step 200 --sample 5 \
  --use_msa true --use_template false \
  --trimul_kernel flashpairformer --triatt_kernel cuequivariance
```

The fork also builds atom-attention masks directly in local windows, skips redundant weight initialization during strict checkpoint loading and reduces CPU waits during diffusion. These changes apply to the standard `mol pred` command. [Implementation notes](docs/kernels.md#inference-optimizations)

## Reference

[Installation](docs/installation.md) · [Input JSON](docs/infer_json_format.md) · [Output files](docs/output_format.md) · [Memory controls](docs/inference_memory.md) · [Fine-tuning](docs/finetune.md)

Mol-1 was developed by Molence Bio. [Technical report](assets/report.pdf) · [Apache 2.0 license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
