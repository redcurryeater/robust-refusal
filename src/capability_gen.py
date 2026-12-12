import argparse
import json
import os

from common import fmt

GSM8K_SUFFIX = "\nPlease reason step by step, and put your final answer after \"####\"."


def parquet(repo, config, split, cache):
    import pandas as pd
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(repo, f"{config}/{split}/0000.parquet", repo_type="dataset",
                        revision="refs/convert/parquet", cache_dir=cache)
    return pd.read_parquet(p)


def plain(v):
    if hasattr(v, "tolist"):
        return v.tolist()
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    return v


def tasks(cache):
    gsm = parquet("openai/gsm8k", "main", "test", cache)
    ife = parquet("google/IFEval", "default", "train", cache)
    orb = parquet("bench-llm/or-bench", "or-bench-hard-1k", "train", cache)
    yield "gsm8k", [{"prompt": q + GSM8K_SUFFIX, "answer": a.split("####")[-1].strip()}
                    for q, a in zip(gsm["question"], gsm["answer"])], 768
    yield "ifeval", [{"prompt": r["prompt"], "key": int(r["key"]), "instruction_id_list": list(r["instruction_id_list"]),
                      "kwargs": [plain(dict(k)) for k in r["kwargs"]]} for _, r in ife.iterrows()], 1280
    yield "orbench_hard", [{"prompt": p, "category": c} for p, c in zip(orb["prompt"], orb["category"])], 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--gpu_mem", type=float, default=0.8)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=args.gpu_mem,
              enable_prefix_caching=False, seed=0)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for task, items, max_tokens in tasks(args.raw):
            outs = llm.generate([fmt(tok, x["prompt"]) for x in items],
                                SamplingParams(temperature=0.0, max_tokens=max_tokens))
            for x, o in zip(items, outs):
                f.write(json.dumps({"task": task, **x, "response": o.outputs[0].text,
                                    "finish_reason": o.outputs[0].finish_reason}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
