"""
Task evaluation module, part 2: GSM8K (grade-school math word problems).

Tests structured, multi-step reasoning -- the kind of task where a single
wrong token/number can break the whole answer. This is the key contrast
to WikiText-2 perplexity (general fluency), and central to the paper's
hypothesis: does quantization hurt structured reasoning more than fluency?

Method: few-shot prompting (standard for GSM8K), extract the final numeric
answer from the model's output, compare to ground truth.
"""

import re
import torch
from datasets import load_dataset


# A small, fixed set of few-shot examples (standard GSM8K style: show the
# model a worked example with step-by-step reasoning before asking it to
# solve a new problem). Using a FIXED prompt prefix keeps this consistent
# across every model/precision we test -- fair comparison.
FEW_SHOT_PREFIX = """Q: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?
A: In April, Natalia sold 48 clips. In May, she sold half as many, which is 48 / 2 = 24 clips. Altogether she sold 48 + 24 = 72 clips. The answer is 72.

Q: Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?
A: Weng earns $12 per 60 minutes, so per minute she earns 12 / 60 = $0.2. For 50 minutes she earned 50 * 0.2 = $10. The answer is 10.

"""


def load_gsm8k_subset(num_samples=20, seed=42):
    """
    Loads a small, fixed subset of the GSM8K test set. num_samples is kept
    small (default 20) to keep eval time reasonable on Colab -- this is
    a real limitation worth stating explicitly in the paper (small-N task
    eval), same as your first paper's professor flagged, but here at least
    the scoring itself is 100% automatic/objective, not manually judged.
    """
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    dataset = dataset.shuffle(seed=seed).select(range(num_samples))
    return dataset


def extract_final_answer(text):
    """
    Extracts the final numeric answer from a model's generated text.
    Looks for 'The answer is X' pattern first (matches our few-shot
    format), falls back to the last number in the text if that pattern
    isn't found.
    """
    match = re.search(r"[Tt]he answer is\s*\$?(-?[\d,]+\.?\d*)", text)
    if match:
        num_str = match.group(1).replace(",", "")
        try:
            return float(num_str)
        except ValueError:
            pass

    # fallback: last number anywhere in the text
    numbers = re.findall(r"-?[\d,]+\.?\d*", text)
    if numbers:
        try:
            return float(numbers[-1].replace(",", ""))
        except ValueError:
            return None
    return None


def extract_ground_truth(answer_text):
    """GSM8K ground truth answers end with '#### <number>'."""
    match = re.search(r"####\s*(-?[\d,]+\.?\d*)", answer_text)
    if match:
        return float(match.group(1).replace(",", ""))
    return None


def evaluate_gsm8k(model, tokenizer, dataset, max_new_tokens=256):
    """
    Runs the model on each problem in `dataset`, extracts its answer,
    compares to ground truth. Returns accuracy (0-1) and per-item detail.
    """
    correct = 0
    details = []

    for item in dataset:
        prompt = FEW_SHOT_PREFIX + f"Q: {item['question']}\nA:"
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        # Only look at text up to the next "Q:" (stop it from rambling
        # into a new invented question)
        generated = generated.split("\nQ:")[0]

        predicted = extract_final_answer(generated)
        truth = extract_ground_truth(item["answer"])

        is_correct = (predicted is not None and truth is not None
                       and abs(predicted - truth) < 1e-3)
        if is_correct:
            correct += 1

        details.append({
            "question": item["question"][:80] + "...",
            "predicted": predicted,
            "truth": truth,
            "correct": is_correct,
        })

    accuracy = correct / len(dataset)
    return round(accuracy, 3), details


if __name__ == "__main__":
    print("Import this module's functions after loading a model via harness.py")
