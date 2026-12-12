"""
Core benchmarking harness for: Task-Dependent Degradation Under Post-Training
Quantization.

Loads a model at a given precision (FP16 / INT8 / INT4-NF4), then measures:
- throughput (tokens/sec)
- peak VRAM (GB)
- perplexity on WikiText-2        (eval_perplexity.py)
- GSM8K accuracy                  (eval_gsm8k.py)
- HumanEval pass@1                (eval_humaneval.py)

Requires: torch, transformers, accelerate, bitsandbytes, datasets, and a CUDA GPU.
"""

import gc
import time
import warnings
import logging
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Suppress bitsandbytes per-matmul warning spam (fires on every layer, every
# token -- otherwise it floods the output and makes the run look frozen).
warnings.filterwarnings("ignore")
logging.getLogger("bitsandbytes").setLevel(logging.ERROR)


# ---------------------------------------------------------------------------
# 1. Precision configs
# ---------------------------------------------------------------------------

def get_quant_config(precision: str):
    """
    Returns (torch_dtype, quantization_config) for a precision label.
    precision: one of "fp16", "int8", "int4"
    """
    if precision == "fp16":
        return torch.float16, None
    elif precision == "int8":
        return None, BitsAndBytesConfig(load_in_8bit=True)
    elif precision == "int4":
        return None, BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        raise ValueError(f"Unknown precision: {precision}")


# ---------------------------------------------------------------------------
# 2. Model loading and GPU cleanup
# ---------------------------------------------------------------------------

def clear_gpu_memory():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def load_model(model_name: str, precision: str):
    torch_dtype, quant_config = get_quant_config(precision)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {"device_map": "cuda"}
    if torch_dtype is not None:
        kwargs["dtype"] = torch_dtype
    if quant_config is not None:
        kwargs["quantization_config"] = quant_config

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# 3. Benchmarked generation (warm-up + multi-run averaging)
# ---------------------------------------------------------------------------

def benchmark_generation(model, tokenizer, prompt, max_new_tokens=50,
                         num_runs=3, warmup=True):
    """
    Runs generation `num_runs` times; returns averaged throughput, peak VRAM
    and the last generated text (as a sanity check).
    """
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    # Warm-up: the first generate() call includes CUDA kernel setup time.
    # It is run but not timed.
    if warmup:
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=10, do_sample=False)
        torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    run_times = []
    run_token_counts = []
    last_output_text = None

    for _ in range(num_runs):
        torch.cuda.synchronize()
        start = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,  # greedy: deterministic, fair across precisions
            )
        torch.cuda.synchronize()
        end = time.time()

        run_times.append(end - start)
        run_token_counts.append(outputs.shape[1] - inputs["input_ids"].shape[1])
        last_output_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    avg_elapsed = sum(run_times) / len(run_times)
    avg_tokens = sum(run_token_counts) / len(run_token_counts)

    return {
        "tokens_per_sec": round(avg_tokens / avg_elapsed, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "avg_elapsed_sec": round(avg_elapsed, 3),
        "num_runs": num_runs,
        "sample_output": last_output_text,
    }


# ---------------------------------------------------------------------------
# 4. One full configuration: load -> benchmark -> evaluate -> cleanup
# ---------------------------------------------------------------------------

def run_single_config(model_name: str, precision: str, prompt: str,
                      max_new_tokens=50, num_runs=3,
                      eval_perplexity=False, perplexity_text=None,
                      eval_gsm8k=False, gsm8k_data=None,
                      eval_humaneval=False, humaneval_data=None):
    print(f"\n=== {model_name} | {precision} ===")
    clear_gpu_memory()
    try:
        model, tokenizer = load_model(model_name, precision)
        result = benchmark_generation(model, tokenizer, prompt,
                                      max_new_tokens=max_new_tokens,
                                      num_runs=num_runs)
        result["model"] = model_name
        result["precision"] = precision
        result["status"] = "ok"
        result["perplexity"] = None
        result["gsm8k_accuracy"] = None
        result["humaneval_accuracy"] = None

        print(f"Throughput: {result['tokens_per_sec']} tok/s")
        print(f"Peak VRAM:  {result['peak_vram_gb']} GB")
        print(f"Sample:     {result['sample_output'][:100]}...")

        # Each task evaluation has its own try/except, so an out-of-memory
        # error in one step does not discard the results already collected.
        if eval_perplexity and perplexity_text is not None:
            try:
                from eval_perplexity import compute_perplexity
                ppl = compute_perplexity(model, tokenizer, perplexity_text)
                result["perplexity"] = ppl
                print(f"Perplexity: {ppl}")
            except torch.cuda.OutOfMemoryError:
                print("  (perplexity OOM'd for this config)")
                result["perplexity"] = "oom"
                clear_gpu_memory()

        if eval_gsm8k and gsm8k_data is not None:
            try:
                from eval_gsm8k import evaluate_gsm8k
                acc, _ = evaluate_gsm8k(model, tokenizer, gsm8k_data)
                result["gsm8k_accuracy"] = acc
                print(f"GSM8K accuracy: {acc}")
            except torch.cuda.OutOfMemoryError:
                print("  (GSM8K OOM'd for this config)")
                result["gsm8k_accuracy"] = "oom"
                clear_gpu_memory()

        if eval_humaneval and humaneval_data is not None:
            try:
                from eval_humaneval import evaluate_humaneval
                acc, _ = evaluate_humaneval(model, tokenizer, humaneval_data)
                result["humaneval_accuracy"] = acc
                print(f"HumanEval pass@1: {acc}")
            except torch.cuda.OutOfMemoryError:
                print("  (HumanEval OOM'd for this config)")
                result["humaneval_accuracy"] = "oom"
                clear_gpu_memory()

        del model, tokenizer

    except torch.cuda.OutOfMemoryError:
        print(f"OUT OF MEMORY at {model_name} | {precision} -- "
              f"skipping, recording as OOM.")
        result = {
            "model": model_name,
            "precision": precision,
            "status": "oom",
            "tokens_per_sec": None,
            "peak_vram_gb": None,
            "sample_output": None,
            "perplexity": None,
            "gsm8k_accuracy": None,
            "humaneval_accuracy": None,
        }

    clear_gpu_memory()
    return result
