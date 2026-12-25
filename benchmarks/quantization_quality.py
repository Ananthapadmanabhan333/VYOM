"""Speed and quality of the shipped base model for each INT8 setting. Run one setting at a time:

    python benchmarks/quantization_quality.py float32|int8_all|int8_shipped

Needs Qwen/Qwen2.5-0.5B-Instruct and the imdb dataset. Quality is perplexity on the first 128
tokens of 15 random IMDB test reviews (seed 0), lower is better. Speed is greedy decoding.
"""
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from neurograph.model import quantize_base_lm

MODEL, TEXTS, NEW_TOKENS, THREADS = "Qwen/Qwen2.5-0.5B-Instruct", 15, 48, 8


def main(setting: str) -> None:
    torch.set_num_threads(THREADS)
    data = load_dataset("imdb", split="test")
    texts = [data[i]["text"] for i in random.Random(0).sample(range(len(data)), 200)][:TEXTS]
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    if setting == "int8_all":
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    elif setting == "int8_shipped":
        model = quantize_base_lm(model)
    elif setting != "float32":
        raise SystemExit(__doc__)
    nll, count = 0.0, 0
    with torch.no_grad():
        for text in texts:
            ids = tok(text, return_tensors="pt", truncation=True, max_length=128)["input_ids"]
            nll += torch.nn.functional.cross_entropy(model(ids).logits[0, :-1].float(), ids[0, 1:], reduction="sum").item()
            count += ids.shape[1] - 1
        chat = tok.apply_chat_template([{"role": "user", "content": "Explain how a rainbow forms."}],
                                       add_generation_prompt=True, return_tensors="pt")
        speeds = []
        for _ in range(3):
            start = time.perf_counter()
            out = model.generate(chat, attention_mask=torch.ones_like(chat), max_new_tokens=NEW_TOKENS,
                                 min_new_tokens=NEW_TOKENS, do_sample=False, pad_token_id=tok.eos_token_id)
            speeds.append(NEW_TOKENS / (time.perf_counter() - start))
    result = {"perplexity": round(math.exp(nll / count), 1), "tokens_per_s_median": round(sorted(speeds)[1], 1),
              "sample": tok.decode(out[0, chat.shape[1]:], skip_special_tokens=True)}
    path = Path(__file__).parent / "results" / "quantization.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "model": MODEL, "texts": TEXTS, "new_tokens": NEW_TOKENS, "threads": THREADS, "torch": torch.__version__, "settings": {}}
    results["settings"][setting] = result
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(setting, result)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
