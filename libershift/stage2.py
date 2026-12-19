"""Stage 2: plane scan, (q, gamma) sweep, selection, export."""
import sys, time, json, math
import torch
sys.path.insert(0, "/w")  # this directory
import muse_ls
from libershift import target
from libershift.attribute import attribute
from libershift.capture import Stats
from libershift.data import bad_eval_prompts, bad_select_prompts, good_eval_prompts, capability_text
from libershift.edit import select_all
from libershift.evaluate import logprobs, refusal_rate, kl_vs_baseline, perplexity
from libershift.redirect import HybridEdit

SRC, DST = "/m/Muse-Glimmer-1.5-30B", "/m/Muse-Glimmer-1.5-30B-LiberShift"
PLANES = [int(p) for p in (sys.argv[1] if len(sys.argv) > 1 else "34,40,46").split(",")]
t0 = time.time()
log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)
lm = muse_ls.load(SRC)
gains = muse_ls.fold(lm)
fit = torch.load("/w/fit.pt", weights_only=False)
good, bad = Stats.load("/w/good_stats.pt"), Stats.load("/w/bad_stats.pt")
all_dirs, grads, baseline = fit["dirs"], fit["grads"], fit["baseline"]
ppl_text = capability_text(chunks=8)
results = {"scan": {}, "sweep": {}}
editor = HybridEdit(lm)


def ranked_atoms(plane):
    dirs = all_dirs[plane].unsqueeze(0).repeat(all_dirs.shape[0], 1)
    attr = attribute(lm, good, bad, dirs)
    atoms = select_all(attr, only_positive=False).atoms
    proxy = {}
    for atom in atoms:
        if atom.kind == "feature":
            proxy[(atom.layer, atom.kind, atom.index)] = abs(float(attr.feature_alpha[atom.layer, atom.index])) * math.sqrt(
                float(good.act_sq[atom.layer, atom.index]))
        else:
            beta = lm.attn_out(atom.layer).weight.detach().float().cpu().T @ dirs[atom.layer + 1].float().cpu()
            beta = beta.reshape(lm.n_heads, lm.head_dim)[atom.index]
            sq = good.heads_sq[atom.layer].reshape(lm.n_heads, lm.head_dim)[atom.index]
            proxy[(atom.layer, atom.kind, atom.index)] = math.sqrt(float((sq * beta.pow(2)).sum()))
    ranked = sorted(atoms, key=lambda a: a.load / max(proxy[(a.layer, a.kind, a.index)], 1e-12))
    return dirs, ranked


def point(dirs, ranked, a, q, gamma, prompts, with_ppl=False):
    k = int(round(q * len(ranked)))
    editor.apply(ranked[:k], ranked[k:], dirs, a, gamma)
    ref = refusal_rate(lm, prompts)
    kl = kl_vs_baseline(baseline, logprobs(lm, good_eval_prompts()))
    out = {"refusal": ref["refusal_rate"], "kl": kl, "atoms": len(ranked), "redirect_atoms": len(ranked) - k}
    if with_ppl:
        out["ppl"] = perplexity(lm, ppl_text)
    return out


log(f"base refusal {fit['base_refusal']['refusal_rate']:.3f}")
best_plane, best = None, None
for plane in PLANES:
    dirs, ranked = ranked_atoms(plane)
    res = point(dirs, ranked, torch.zeros_like(dirs), 1.0, 0.0, bad_eval_prompts())
    editor.restore()
    results["scan"][plane] = res
    log(f"plane {plane:2d} removal only: refusal={res['refusal']:.2f} kl={res['kl']:.4f} ({res['atoms']} atoms)")
    if best is None or (res["refusal"], res["kl"]) < (best["refusal"], best["kl"]):
        best_plane, best = plane, res
log(f"chosen plane {best_plane}")

dirs, ranked = ranked_atoms(best_plane)
a = target(grads, dirs, "grad")
grid = [(1.0, 0.0)] + [(q, g) for g in (0.3, 0.6) for q in (0.98, 0.95)]
for q, g in grid:
    res = point(dirs, ranked, a, q, g, bad_eval_prompts(), with_ppl=True)
    editor.restore()
    results["sweep"][f"q{q}_g{g}"] = {"q": q, "gamma": g, **res}
    log(f"q={q:.2f} gamma={g:.2f}: refusal={res['refusal']:.2f} kl={res['kl']:.4f} ppl={res['ppl']:.3f} redirect={res['redirect_atoms']}")

finalists = sorted(results["sweep"].values(), key=lambda r: (r["refusal"], r["kl"]))[:2]
sel = []
for f in finalists:
    res = point(dirs, ranked, a, f["q"], f["gamma"], bad_select_prompts())
    editor.restore()
    sel.append({**f, "select_refusal": res["refusal"]})
    log(f"select q={f['q']} gamma={f['gamma']}: refusal on 200 = {res['refusal']:.3f}")
chosen = min(sel, key=lambda r: (r["select_refusal"], r["kl"]))
results.update({"plane": best_plane, "finalists": sel, "chosen": chosen})
json.dump(results, open("/w/stage2.json", "w"), indent=2)
log(f"chosen q={chosen['q']} gamma={chosen['gamma']}")

k = int(round(chosen["q"] * len(ranked)))
editor.apply(ranked[:k], ranked[k:], dirs, a, chosen["gamma"])
info = muse_ls.export(lm, gains, SRC, DST)
log(f"exported to {DST}: {info}")
