# Task-dependent effects of post-training quantization on sub-8B language models

A small, reproducible benchmark of how 8-bit and 4-bit post-training quantization changes the speed, memory use and task accuracy of two open language models, run on a free-tier Google Colab T4 GPU.

**Author:** Muhammad Saad Javed
**Status:** independent student project; written report in progress. Not peer reviewed.

## What this is (and is not)

- It **is** a replication-style study on small models and commodity hardware, with open, fully automated scoring and a pipeline anyone with a GPU can rerun.
- It is **not** a new discovery. Earlier work, for example [Li et al., 2025, "Quantization Meets Reasoning"](https://arxiv.org/abs/2501.03035), already reports that low-bit quantization hurts math reasoning more than general language metrics. My results are consistent with that, on different (smaller) models.
- The task samples are small (20 problems each), so the accuracy results are suggestive, not statistically conclusive. See [Limitations](#limitations).

## Setup

| | |
|---|---|
| Models | `microsoft/Phi-3-mini-4k-instruct` (~3.8B), `Qwen/Qwen2-7B-Instruct` (~7B) |
| Precisions | FP16 (baseline), INT8 (LLM.int8() via bitsandbytes), INT4 (NF4 with double quantization, bitsandbytes) |
| Hardware | one NVIDIA T4 (~15 GB VRAM), Google Colab free tier |
| Mode | pure inference, no fine-tuning; weights used as released |
| Decoding | greedy (`do_sample=False`), one warm-up run, then 3 timed runs averaged |

Metrics:

- **Throughput** (tokens/s) and **peak VRAM** (GB) during generation.
- **Perplexity** on the first 20,000 characters of WikiText-2 (test), sliding window, stride 512, window 1024. A proxy for general fluency.
- **GSM8K** accuracy: 20 problems, 2-shot prompt, final number extracted by regex, exact match.
- **HumanEval** pass@1: 20 problems, generated code run against the official tests in a subprocess with a 5 s timeout.

GSM8K and HumanEval problems are sampled once with a fixed seed (42), so every configuration sees the same problems.

## Results

| Model | Precision | tok/s | Peak VRAM (GB) | Perplexity | GSM8K | HumanEval |
|---|---|---|---|---|---|---|
| Phi-3-mini | FP16 | 27.01 | 7.67 | 5.977 | 0.90 | 0.70 |
| Phi-3-mini | INT8 | 9.29 | 4.06 | 6.095 | 0.90 | 0.75 |
| Phi-3-mini | INT4 | 15.75 | 2.30 | 6.458 | 0.85 | 0.60 |
| Qwen2-7B | FP16 | 15.50 | 15.25 | OOM | 0.80 | 0.60 |
| Qwen2-7B | INT8 | 5.74 | 8.75 | 8.384 | 0.75 | 0.65 |
| Qwen2-7B | INT4 | 14.34 | 5.60 | 8.568 | 0.70 | 0.60 |

`OOM`: Qwen2-7B at FP16 fits for generation (15.25 GB) but ran out of memory during the perplexity pass on the 15 GB T4. Throughput, VRAM and task accuracy for that configuration are valid. Raw numbers: [`quantization_results.csv`](quantization_results.csv).

![Accuracy vs precision](figures/accuracy_vs_precision.png)

![Throughput vs VRAM](figures/throughput_vs_vram.png)

### What the numbers suggest

- **Memory:** 4-bit cuts peak VRAM by about 70% for Phi-3-mini (7.67 to 2.30 GB) and 63% for Qwen2-7B (15.25 to 5.60 GB).
- **Math vs fluency:** GSM8K accuracy fell with precision for both models (Phi-3: 0.90 to 0.85, Qwen2: 0.80 to 0.70), while perplexity moved little (+8% for Phi-3 from FP16 to INT4; +2% for Qwen2 from INT8 to INT4, since its FP16 value is missing). This matches the published pattern, but with 20 problems the GSM8K drops amount to 1 to 2 problems and should not be over-read.
- **Code:** HumanEval shows no consistent trend. At n=20 it is inconclusive, not evidence that code is unaffected.
- **Speed:** INT8 was the slowest setting on this GPU for both models, slower than both FP16 and INT4. This is likely the overhead of the LLM.int8() mixed-precision scheme, but I did not profile it. INT4 was the better memory/speed compromise here.
- Throughput varies between runs (Phi-3 FP16 ranged from 17.9 to 27.2 tok/s across my runs), so treat the speed numbers as approximate.

## Reproduce it

On a machine with a CUDA GPU:

```bash
pip install -r requirements.txt
huggingface-cli login      # only if a model requires it
python run_experiments.py  # about 40-60 min on a T4; saves quantization_results.csv after each config
python make_figures.py     # regenerates figures/ from the CSV
```

On Google Colab: set the runtime to a T4 GPU, upload this folder, then run `!pip install -q transformers accelerate datasets pandas "bitsandbytes>=0.46.1"` followed by `!python run_experiments.py`. Quote the bitsandbytes version, or the shell treats `>=` as a redirect.

Expected on a rerun: accuracy, perplexity and VRAM should match closely; throughput will differ.

## Files

| File | Purpose |
|---|---|
| `harness.py` | Loads a model at a given precision; measures throughput and VRAM; calls the evaluations |
| `eval_perplexity.py` | WikiText-2 sliding-window perplexity |
| `eval_gsm8k.py` | GSM8K few-shot evaluation |
| `eval_humaneval.py` | HumanEval evaluation with sandboxed subprocess execution |
| `run_experiments.py` | Runs the full 2 models x 3 precisions grid |
| `make_figures.py` | Builds the charts from the CSV |
| `quantization_results.csv` | Results table |

## Limitations

- **Small samples:** 20 problems per benchmark means one problem is 5 percentage points. Differences of one or two problems are within noise. A larger run (100+ problems) is the obvious next step.
- **Two models, one GPU, one run of each configuration.** No confidence intervals.
- **Missing cell:** perplexity for Qwen2-7B FP16 (out of memory on the T4).
- **Single quantization toolchain:** bitsandbytes only. AWQ and GPTQ results may differ.
- **Perplexity** uses a 20,000-character excerpt, not the full test set.

## References

1. T. Dettmers, M. Lewis, Y. Belkada, L. Zettlemoyer, "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale," NeurIPS 2022. arXiv:2208.07339
2. T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer, "QLoRA: Efficient Finetuning of Quantized LLMs," NeurIPS 2023. arXiv:2305.14314
3. K. Cobbe et al., "Training Verifiers to Solve Math Word Problems" (GSM8K), 2021. arXiv:2110.14168
4. M. Chen et al., "Evaluating Large Language Models Trained on Code" (HumanEval), 2021. arXiv:2107.03374
5. Related finding: "Quantization Meets Reasoning: Exploring LLM Low-Bit Quantization Degradation for Mathematical Reasoning," 2025. arXiv:2501.03035

## How this was made

I designed and ran this project with significant help from an AI assistant (Claude). The assistant helped design the experiment, write the evaluation code and draft text. I ran all experiments on Colab, debugged the environment issues, checked the results and calculations, read the related papers, and rewrote parts of the report. I can explain every part of the pipeline and the results.
