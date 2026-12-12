import argparse
import json
import os

from common import fmt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_tokens", type=int, default=384)
    ap.add_argument("--gpu_mem", type=float, default=0.8)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rows = json.load(open(args.prompts, encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=args.gpu_mem,
              enable_prefix_caching=False, seed=0)
    outs = llm.generate([fmt(tok, r["prompt"]) for r in rows], SamplingParams(temperature=0.0, max_tokens=args.max_tokens))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r, o in zip(rows, outs):
            f.write(json.dumps({**r, "response": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason},
                               ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
