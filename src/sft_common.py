import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from common import fmt, get_layers

CHUNK = 512
MIXERS = ("self_attn", "linear_attn")


def end_of_turn_id(tok):
    return tok.convert_tokens_to_ids("<|im_end|>")


def encode_example(tok, prompt, response, max_len, extra_masked=0):
    p = tok(fmt(tok, prompt), add_special_tokens=False).input_ids
    a = tok(response, add_special_tokens=False).input_ids + [end_of_turn_id(tok)]
    ids = (p + a)[:max_len]
    start = min(len(p) + extra_masked, len(ids))
    return ids, start


def collate(items, pad_id):
    T = max(len(x) for x, _ in items)
    ids = torch.full((len(items), T), pad_id, dtype=torch.long)
    att = torch.zeros((len(items), T), dtype=torch.long)
    lm = torch.zeros((len(items), T), dtype=torch.bool)
    for i, (x, start) in enumerate(items):
        ids[i, :len(x)] = torch.tensor(x)
        att[i, :len(x)] = 1
        lm[i, max(start - 1, 0):len(x) - 1] = True
    return ids.cuda(), att.cuda(), lm.cuda()


def token_ce(model, head, ids, att, lm):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hs = model(input_ids=ids, attention_mask=att, output_hidden_states=True, logits_to_keep=1).hidden_states[-1]
    hs, tgt = hs[lm], ids[:, 1:][lm[:, :-1]]

    def chunk(h, t):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = head(h).float()
        return F.cross_entropy(logits, t, reduction="none")

    ce = torch.cat([checkpoint(chunk, hs[i:i + CHUNK], tgt[i:i + CHUNK], use_reentrant=False)
                    for i in range(0, hs.shape[0], CHUNK)])
    return ce, lm.nonzero()[:, 0]


def decoder_linear_names(model):
    layers = get_layers(model)
    prefix = next(n for n, m in model.named_modules() if m is layers)
    names, coverage = [], {}
    for i, layer in enumerate(layers):
        mixer = next(nm for nm, _ in layer.named_children() if nm in MIXERS)
        for n, m in layer.named_modules():
            if isinstance(m, nn.Linear):
                names.append(f"{prefix}.{i}.{n}")
                part = "mixer" if n.startswith(mixer) else ("mlp" if n.startswith("mlp") else "other")
                coverage.setdefault(i, {}).setdefault(part, []).append(n)
    missing = [i for i in range(len(layers)) if "mixer" not in coverage.get(i, {}) or "mlp" not in coverage.get(i, {})]
    assert not missing, f"layers without adapted mixer or mlp: {missing}"
    return names, coverage


def wrap_lora(model, rank, alpha, dropout, out):
    from peft import LoraConfig, get_peft_model
    names, coverage = decoder_linear_names(model)
    os.makedirs(out, exist_ok=True)
    json.dump({"n_modules": len(names), "modules": names, "per_layer": coverage},
              open(os.path.join(out, "lora_modules.json"), "w"), indent=1)
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, bias="none",
                                             target_modules=names, task_type="CAUSAL_LM"))
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    bad = {p.dtype for p in model.parameters() if p.requires_grad and p.dtype != torch.float32}
    assert not bad, f"trainable parameters not float32: {bad}"
    return model


def save_merged(model, tok, out):
    merged = model.merge_and_unload().to(torch.bfloat16)
    merged.save_pretrained(os.path.join(out, "model"), safe_serialization=True)
    tok.save_pretrained(os.path.join(out, "model"))


@torch.no_grad()
def export_check(model, head, tok, batch, out, save=save_merged, tol=0.03):
    from common import load_model
    was = model.training
    model.eval()
    before = token_ce(model, head, *batch)[0].mean().item()
    model.train(was)
    save(model, tok, out)
    _, reloaded = load_model(os.path.join(out, "model"), dtype=torch.bfloat16)
    reloaded.eval()
    after = token_ce(reloaded, reloaded.get_output_embeddings(), *batch)[0].mean().item()
    res = {"loss_in_memory": before, "loss_reloaded": after, "rel_diff": abs(after - before) / max(before, 1e-6),
           "tol": tol, "passes": abs(after - before) / max(before, 1e-6) < tol}
    del reloaded
    torch.cuda.empty_cache()
    if not res["passes"]:
        import shutil
        shutil.rmtree(os.path.join(out, "model"), ignore_errors=True)
        raise AssertionError(f"export check failed, model removed: {res}")
    json.dump(res, open(os.path.join(out, "export_check.json"), "w"), indent=1)
    return res
