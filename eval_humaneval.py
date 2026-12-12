"""
Task evaluation module, part 3: HumanEval (code generation).

Tests whether the model can write a correct Python function body given a
signature + docstring. This is the other "structured task" alongside
GSM8K -- together they test the paper's core hypothesis: does
quantization hurt precise, structured output more than general fluency?

Method: standard HumanEval pass@1 -- generate one completion per problem,
run the official unit tests against it, score pass/fail. Since this means
running MODEL-GENERATED code, we execute it in a subprocess with a
timeout so a broken/infinite-looping generation can't hang the whole run.
"""

import re
import subprocess
import sys
import tempfile
import os
import torch
from datasets import load_dataset


def load_humaneval_subset(num_samples=20, seed=42):
    """
    Loads a small, fixed subset of HumanEval. Same rationale as GSM8K:
    kept small (default 20) to keep eval time reasonable on Colab --
    a stated scope limitation, with fully automatic/objective scoring.
    """
    dataset = load_dataset("openai/openai_humaneval", split="test")
    dataset = dataset.shuffle(seed=seed).select(range(num_samples))
    return dataset


def extract_code_completion(generated_text, prompt):
    """
    The model generates text continuing from `prompt` (a function
    signature + docstring). We want just the function body it added,
    stopping at the next function def / class def / if __name__ block
    (models often ramble past the first function).
    """
    completion = generated_text[len(prompt):] if generated_text.startswith(prompt) else generated_text

    # Stop at common "start of a new block" markers to avoid grabbing
    # extra rambling/invented code after the first function.
    stop_patterns = [r"\ndef ", r"\nclass ", r"\nif __name__", r"\nprint\("]
    for pat in stop_patterns:
        match = re.search(pat, completion)
        if match:
            completion = completion[:match.start()]

    return completion


def run_test_in_subprocess(full_code, timeout=5):
    """
    Writes `full_code` (candidate function + test code) to a temp file
    and runs it in a fresh subprocess with a timeout. This isolates
    execution -- if generated code hangs, crashes, or misbehaves, it
    can't affect our main process, and we just time it out / mark fail.
    """
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(full_code)
        temp_path = f.name

    try:
        result = subprocess.run(
            [sys.executable, temp_path],
            capture_output=True,
            timeout=timeout,
        )
        passed = (result.returncode == 0)
    except subprocess.TimeoutExpired:
        passed = False
    finally:
        os.unlink(temp_path)

    return passed


def evaluate_humaneval(model, tokenizer, dataset, max_new_tokens=256):
    """
    Runs the model on each HumanEval problem, extracts the code
    completion, and checks correctness against the official test cases.
    Returns pass@1 accuracy (0-1) and per-item detail.
    """
    correct = 0
    details = []

    for item in dataset:
        prompt = item["prompt"]  # function signature + docstring
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        full_generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        completion = extract_code_completion(full_generated, prompt)

        # Assemble: prompt + model's completion + official test suite
        full_code = prompt + completion + "\n\n" + item["test"] + \
            f"\n\ncheck({item['entry_point']})\n"

        passed = run_test_in_subprocess(full_code)
        if passed:
            correct += 1

        details.append({
            "task_id": item["task_id"],
            "passed": passed,
        })

    accuracy = correct / len(dataset)
    return round(accuracy, 3), details


if __name__ == "__main__":
    print("Import this module's functions after loading a model via harness.py")
