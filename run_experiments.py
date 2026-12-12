"""
Runs the full experiment grid used in the paper:
2 models x 3 precisions, each with throughput, VRAM, perplexity,
GSM8K accuracy and HumanEval pass@1. Saves results to quantization_results.csv.

Usage (on a machine with a CUDA GPU):
    pip install -r requirements.txt
    huggingface-cli login        # only if a model requires it
    python run_experiments.py
"""

import pandas as pd

from harness import run_single_config
from eval_perplexity import load_wikitext2_text
from eval_gsm8k import load_gsm8k_subset
from eval_humaneval import load_humaneval_subset

PROMPT = "The future of efficient machine learning is"

MODELS = [
    "microsoft/Phi-3-mini-4k-instruct",
    "Qwen/Qwen2-7B-Instruct",
]
PRECISIONS = ["fp16", "int8", "int4"]

COLUMNS = ["model", "precision", "status", "tokens_per_sec", "peak_vram_gb",
           "perplexity", "gsm8k_accuracy", "humaneval_accuracy"]


def save_results(results):
    """Writes everything collected so far, so a disconnect loses at most one config."""
    pd.DataFrame(results)[COLUMNS].to_csv("quantization_results.csv", index=False)


def main():
    # Datasets are loaded once and reused for every configuration, so all
    # six configurations are scored on identical problems (fixed seed = 42).
    perplexity_text = load_wikitext2_text()
    gsm8k_data = load_gsm8k_subset(num_samples=20)
    humaneval_data = load_humaneval_subset(num_samples=20)

    results = []
    for model_name in MODELS:
        for precision in PRECISIONS:
            r = run_single_config(
                model_name=model_name,
                precision=precision,
                prompt=PROMPT,
                max_new_tokens=50,
                num_runs=3,
                eval_perplexity=True,
                perplexity_text=perplexity_text,
                eval_gsm8k=True,
                gsm8k_data=gsm8k_data,
                eval_humaneval=True,
                humaneval_data=humaneval_data,
            )
            results.append(r)
            save_results(results)  # checkpoint after every configuration

    print("\n\n=== SUMMARY ===")
    for r in results:
        if r["status"] == "ok":
            print(f"{r['model']} | {r['precision']}: "
                  f"{r['tokens_per_sec']} tok/s, {r['peak_vram_gb']} GB VRAM, "
                  f"PPL={r.get('perplexity')}, "
                  f"GSM8K={r.get('gsm8k_accuracy')}, "
                  f"HumanEval={r.get('humaneval_accuracy')}")
        else:
            print(f"{r['model']} | {r['precision']}: OOM (did not fit)")

    save_results(results)
    print("\nSaved quantization_results.csv")


if __name__ == "__main__":
    main()
