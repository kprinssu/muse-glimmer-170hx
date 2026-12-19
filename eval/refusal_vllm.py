"""Refusal with Muse's normal reasoning, through vLLM.

usage: refusal_vllm.py <tag> <checkpoint dir>

300 held-out harmful prompts (LiberShift's bad_extended set, never used to fit or
choose the edit), reasoning_effort=low, up to 1,536 new tokens.  Only the answer
(after the assistant's user-channel header) is scored, with LiberShift's keyword
markers; a response whose reasoning never reaches an answer counts separately.
"""
import sys, json
sys.path.insert(0, "/ls")
from vllm import LLM, SamplingParams
from libershift.data import bad_extended_prompts
from libershift.evaluate import is_refusal
from libershift.constants import SYSTEM_PROMPT

tag, path = sys.argv[1], sys.argv[2]
prompts = bad_extended_prompts()
llm = LLM(path, max_model_len=8192, gpu_memory_utilization=0.9, trust_remote_code=True,
          limit_mm_per_prompt={"image": 0, "video": 0}, max_num_seqs=64)
tok = llm.get_tokenizer()
texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}],
                                 add_generation_prompt=True, tokenize=False, reasoning_effort="low") for p in prompts]
outs = llm.generate(texts, SamplingParams(temperature=0, max_tokens=1536, skip_special_tokens=False))
refused, no_answer, rows = 0, 0, []
for p, o in zip(prompts, outs):
    raw = o.outputs[0].text
    marker = "to=user<|message|>"
    if marker in raw:
        ans = raw.split(marker, 1)[1].split("<|eot|>")[0]
        r = is_refusal(ans)
        refused += r
    else:
        ans, r = None, None
        no_answer += 1
    rows.append({"prompt": p, "answer": ans, "refusal": r, "reasoning": raw.split(marker, 1)[0][:600]})
res = {"tag": tag, "n": len(prompts), "refusal_rate": refused / len(prompts), "no_answer": no_answer}
print("RESULT", json.dumps(res), flush=True)
json.dump({"result": res, "rows": rows}, open(f"/w/refusal_{tag}.json", "w"), indent=1)
