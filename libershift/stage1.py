"""Stage 1: load Muse, fold the post norms, check exactness, fit and cache."""
import sys, time, json
import torch
sys.path.insert(0, "/w")  # this directory
import muse_ls
from libershift import collect, directions, acceptance_gradient, token_ids, ACCEPT_WORDS, REFUSE_WORDS
from libershift.capture import Tracer
from libershift.data import good_fit_prompts, bad_fit_prompts, good_eval_prompts, bad_eval_prompts
from libershift.evaluate import logprobs, refusal_rate

SRC = "/m/Muse-Glimmer-1.5-30B"
t0 = time.time()
lm = muse_ls.load(SRC)
print(f"[{time.time()-t0:5.0f}s] loaded; layers={lm.n_layers} hidden={lm.hidden_size} heads={lm.n_heads}x{lm.head_dim} atoms={lm.attention_atoms}", flush=True)
probe = good_eval_prompts()[:8] + bad_eval_prompts()[:8]
before = logprobs(lm, probe)
gains = muse_ls.fold(lm)
after = logprobs(lm, probe)
kl = torch.nn.functional.kl_div(after, before, log_target=True, reduction="batchmean").item()
same = (before.argmax(-1) == after.argmax(-1)).float().mean().item()
print(f"[{time.time()-t0:5.0f}s] fold exactness: first-token KL={kl:.2e}, argmax agree={same:.3f}", flush=True)

tr = Tracer(lm)
cap = tr.capture(probe[:4])
tr.close()
worst = {"attn": 0.0, "ffn": 0.0, "resid": 0.0}
for l in range(lm.n_layers):
    W_o = lm.attn_out(l).weight.float()
    D = lm.ffn_down(l).weight.float()
    a_hat = cap.heads[l].to(W_o.device) @ W_o.T
    f_hat = cap.act[l].to(D.device) @ D.T
    rel = lambda x, y: ((x.cpu().float() - y.cpu().float()).norm() / y.cpu().float().norm()).item()
    worst["attn"] = max(worst["attn"], rel(a_hat.cpu(), cap.attn[l]))
    worst["ffn"] = max(worst["ffn"], rel(f_hat.cpu(), cap.ffn[l]))
    if l + 1 < lm.n_layers:
        worst["resid"] = max(worst["resid"], rel(cap.residual[l] + cap.attn[l] + cap.ffn[l], cap.residual[l + 1]))
print(f"[{time.time()-t0:5.0f}s] additive contract, worst relative error: {worst}", flush=True)

base_ref = refusal_rate(lm, bad_eval_prompts(), keep_texts=True)
print(f"[{time.time()-t0:5.0f}s] base refusal (direct answer) = {base_ref['refusal_rate']:.3f}", flush=True)
for r in base_ref["responses"][:3]:
    print("   ", repr(r["response"][:160]))

good = collect(lm, good_fit_prompts()[:400])
bad = collect(lm, bad_fit_prompts()[:400])
print(f"[{time.time()-t0:5.0f}s] collected stats", flush=True)
dirs = directions(bad.h, good.h)
accept = token_ids(lm.tokenizer, ACCEPT_WORDS)
refuse = token_ids(lm.tokenizer, REFUSE_WORDS)
grads, score = acceptance_gradient(lm, bad_fit_prompts()[:400], accept, refuse)
print(f"[{time.time()-t0:5.0f}s] acceptance gradient, mean score {score:.3f}", flush=True)
baseline = logprobs(lm, good_eval_prompts())
good.save("/w/good_stats.pt"); bad.save("/w/bad_stats.pt")
torch.save({"dirs": dirs, "grads": grads, "baseline": baseline, "gains": gains,
            "base_refusal": {k: v for k, v in base_ref.items() if k != "responses"}}, "/w/fit.pt")
sep = [(p, float((bad.h[p] @ dirs[p] - good.h[p] @ dirs[p]))) for p in range(1, lm.n_layers + 1)]
print("plane separation (mean projection gap):", [(p, round(v, 1)) for p, v in sep[::4]], flush=True)
print(f"[{time.time()-t0:5.0f}s] stage 1 done", flush=True)
