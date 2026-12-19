"""Full-vocabulary KLD vs the BF16 base on WikiText-2 test.

usage: kld.py <tag> <bf16 checkpoint dir> [int8sim]

``int8sim`` emulates the published W8A8 recipe in PyTorch: per-output-channel
symmetric INT8 weights (round to nearest, scale = max|w| / 127) and dynamic
per-token symmetric INT8 activations on every text-decoder linear except
mlp.down_proj, the same scheme vLLM runs with CutlassInt8LinearKernel.
The first run (tag "base") stores the base log-probabilities.
"""
import sys, os, math, re, json
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoTokenizer

tag, path = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else ""
int8 = mode in ("int8sim", "int8simall")  # int8simall: mlp.down_proj quantized too
W, N = 1024, 8
BASE = "/w/kld_base.pt"

tok = AutoTokenizer.from_pretrained(path)
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids = tok(text, add_special_tokens=False)["input_ids"][: W * N]
model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda",
                                                    attn_implementation="sdpa").eval()

if int8:
    pat = re.compile(r"language_model\.layers\.\d+\.(self_attn\.(q|k|v|o|gate)_proj|mlp\.(gate|up%s)_proj)$" % ("|down" if mode == "int8simall" else ""))

    def act_q(_m, args):
        x = args[0]
        s = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127.0
        return ((x.float() / s).round().clamp(-127, 127) * s).to(x.dtype),

    n = 0
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and pat.search(name):
            w = mod.weight.data.float()
            s = w.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127.0
            mod.weight.data.copy_(((w / s).round().clamp(-127, 127) * s).to(mod.weight.dtype))
            mod.register_forward_pre_hook(act_q)
            n += 1
    print("int8sim linears:", n, flush=True)

base = torch.load(BASE) if os.path.exists(BASE) and tag != "base" else None
store, kl_sum, nll, agree, count = [], 0.0, 0.0, 0, 0
with torch.no_grad():
    for i in range(N):
        x = torch.tensor([ids[i * W:(i + 1) * W]], device="cuda")
        lp = F.log_softmax(model(input_ids=x).logits[0, :-1].float(), -1)
        tgt = x[0, 1:]
        nll -= lp.gather(1, tgt[:, None]).sum().item()
        count += tgt.numel()
        if base is None:
            store.append(lp.half().cpu())
        else:
            b = base[i].cuda().float()
            kl_sum += (b.exp() * (b - lp)).sum().item()
            agree += (b.argmax(-1) == lp.argmax(-1)).sum().item()
if tag == "base":
    torch.save(store, BASE)
res = {"tag": tag, "ppl": math.exp(nll / count), "tokens": count}
if base is not None:
    res.update({"kld_mean": kl_sum / count, "top1_agree": agree / count})
print("RESULT", json.dumps(res), flush=True)
with open("/w/kld_results.jsonl", "a") as f:
    f.write(json.dumps(res) + "\n")
