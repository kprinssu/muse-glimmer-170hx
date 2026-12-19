import json, shutil, time, glob, os, torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

SRC, DST = "/m/Muse-Glimmer-1.5-30B-LiberShift", "/m/Muse-Glimmer-1.5-30B-LiberShift-W8A8-INT8"
IGNORE = ["re:.*vision.*", "lm_head", "re:.*lm_head$", "re:.*embed_tokens.*",
          "re:.*mlp\\.gate$", "re:.*router$"]  # add "re:.*mlp\\.down_proj$" to keep down_proj BF16 (quality variant)
t = time.time()
model = AutoModelForImageTextToText.from_pretrained(SRC, dtype=torch.bfloat16, device_map="cuda")
print(f"loaded {time.time()-t:.0f}s", flush=True)
recipe = QuantizationModifier(targets="Linear", scheme="W8A8", ignore=IGNORE)
oneshot(model=model, recipe=recipe)
print(f"quantized {time.time()-t:.0f}s", flush=True)
model.save_pretrained(DST, save_compressed=True)
AutoProcessor.from_pretrained(SRC).save_pretrained(DST)
for f in glob.glob(f"{SRC}/*"):
    n = os.path.basename(f)
    if not n.endswith(".safetensors") and n not in ("model.safetensors.index.json", "config.json") and not os.path.exists(f"{DST}/{n}"):
        shutil.copy(f, DST)
q = json.load(open(f"{DST}/config.json"))["quantization_config"]
print("saved", time.time()-t, q["format"], list(q["config_groups"].values())[0]["weights"]["strategy"],
      list(q["config_groups"].values())[0]["input_activations"])
