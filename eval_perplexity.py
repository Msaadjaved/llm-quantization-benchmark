"""
Task evaluation module, part 1: Perplexity (fluency proxy).

Measures how "surprised" the model is by real text from WikiText-2 --
lower perplexity = better fluency/prediction of natural text.

This does NOT require generation -- it's a forward pass with teacher
forcing (the model sees the real next token each step), which is why
it's the simplest of the three task metrics to implement correctly.
"""

import torch
from datasets import load_dataset


def load_wikitext2_text(num_chars=20000):
    """
    Loads a chunk of WikiText-2 test set, concatenated into one string.
    num_chars caps how much text we use -- keeps eval time reasonable
    on Colab. ~20k chars is enough for a stable perplexity estimate
    without taking too long.
    """
    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(dataset["text"])
    return text[:num_chars]


def compute_perplexity(model, tokenizer, text, stride=512, max_length=1024):
    """
    Computes perplexity over `text` using a sliding-window approach
    (standard method -- see HuggingFace's perplexity guide). This avoids
    truncating long text down to one window and gives a more reliable
    estimate.

    Returns a single float: the perplexity score (lower = better).
    """
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids.to(model.device)
    seq_len = input_ids.size(1)

    nll_sum = 0.0
    n_tokens = 0
    prev_end = 0

    for begin in range(0, seq_len, stride):
        end = min(begin + max_length, seq_len)
        trg_len = end - prev_end  # how many new tokens we're scoring this window

        window_ids = input_ids[:, begin:end]
        target_ids = window_ids.clone()
        # mask out the tokens we've already scored in a previous window
        target_ids[:, :-trg_len] = -100

        with torch.no_grad():
            outputs = model(window_ids, labels=target_ids)
            # outputs.loss is the average NLL per (non-masked) token
            num_valid_tokens = (target_ids != -100).sum().item()
            if num_valid_tokens > 0:
                nll_sum += outputs.loss.item() * num_valid_tokens
                n_tokens += num_valid_tokens

        prev_end = end
        if end == seq_len:
            break

    avg_nll = nll_sum / n_tokens
    perplexity = torch.exp(torch.tensor(avg_nll)).item()
    return round(perplexity, 3)


if __name__ == "__main__":
    # Quick standalone test -- requires a model/tokenizer already loaded.
    # In Colab, run this AFTER harness.py's functions are defined, e.g.:
    #
    #   from harness import load_model, clear_gpu_memory
    #   model, tokenizer = load_model("microsoft/Phi-3-mini-4k-instruct", "fp16")
    #   text = load_wikitext2_text()
    #   ppl = compute_perplexity(model, tokenizer, text)
    #   print(f"Perplexity: {ppl}")
    print("Import this module's functions after loading a model via harness.py")
