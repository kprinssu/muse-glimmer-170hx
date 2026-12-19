# Serving image for Muse-Glimmer 1.5 on sm80 (CMP 170HX / A100), from public sources only.
#   docker build -t vllm-kp-sm80:337d72efe serve/
#
# Base: the official vLLM image tagged qwen4 (CUDA 13.2, torch 2.14, Python 3.14). On top of it:
#   1. vLLM from kprinssu/vllm-170hx kp/rebase-337d72efe (= upstream 337d72efe + patches/), Python only;
#      the CUDA kernels come from the upstream precompiled wheel for 337d72efe.
#   2. flashinfer 0.7.7 with the sm80 JIT cache only.
#   3. The vllm-sm80 plugin (kp/plugin-337d72efe).
#   4. LMCache 0.5.9 (optional KV offload, used by serve/docker-compose.yaml).
#   5. SageAttention 2.2.0 built for sm80 + sage-prefill.patch: full-attention prefill at kv >= 32K runs on
#      SageAttention (INT8 QK) when VLLM_SAGE_PREFILL=1. VLLM_SAGE_SPARSE_KEEP < 1 enables
#      FlashInfer block-sparse prefix attention from 32K prefix tokens.
ARG BASE=vllm/vllm-openai:qwen4
FROM ${BASE}
ARG VLLM_REPO=https://github.com/kprinssu/vllm-170hx.git
ARG VLLM_COMMIT=070c819c5b0a12bcffe63768481f814c1f2d56d6
ARG PLUGIN_COMMIT=1e9f5773102b314c32adcf92933aed9b777cb23a
ARG UPSTREAM_WHEEL=337d72efe5d8fb6862c3e3ced61d1d54c4d7d0dc

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN git init -q /opt/vllm-src && cd /opt/vllm-src \
 && git fetch -q --depth 1 "$VLLM_REPO" "$VLLM_COMMIT" && git checkout -q FETCH_HEAD \
 && git init -q /opt/vllm-sm80 && cd /opt/vllm-sm80 \
 && git fetch -q --depth 1 "$VLLM_REPO" "$PLUGIN_COMMIT" && git checkout -q FETCH_HEAD

RUN pip uninstall -y vllm \
 && pip install --no-cache-dir "flashinfer-python==0.7.7" "humming-kernels[cu13]==0.1.21.post1" \
      "PyNvVideoCodec>=3.0.0" "meteorjson>=3.13.0,<4" "huggingface_hub>=2.6.0" setuptools-rust setuptools-scm \
 && pip install --no-cache-dir --no-deps "flashinfer-cubin==0.7.7" --extra-index-url https://flashinfer.ai/whl \
 && (pip uninstall -y flashinfer-jit-cache flashinfer-jit-cache-sm100a flashinfer-jit-cache-sm103a \
      flashinfer-jit-cache-sm120f flashinfer-jit-cache-sm89 flashinfer-jit-cache-sm90a || true) \
 && pip install --no-cache-dir --no-deps "flashinfer-jit-cache-sm80==0.7.7" --index-url https://flashinfer.ai/whl/cu130 \
 && cd /opt/vllm-src \
 && VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT=$UPSTREAM_WHEEL VLLM_MAIN_CUDA_VERSION=13.2 \
    SETUPTOOLS_SCM_PRETEND_VERSION=0.35.0rc2.dev1444+g337d72efe.sm80 \
    pip install --no-cache-dir --no-deps --no-build-isolation . \
 && pip install --no-cache-dir --no-deps /opt/vllm-sm80

# LMCache pins older torch/transformers: install it without deps, then only what is missing, pinned to the image.
RUN pip freeze | grep -vE "^(-e |#)|@ file:" > /tmp/constraints.txt \
 && pip install --no-cache-dir --no-deps "lmcache==0.5.9" \
 && missing=$(pip check 2>/dev/null | sed -nE "s/^lmcache [^ ]+ requires ([^,]+), which is not installed\.$/\1/p" | sort -u) \
 && echo "missing: $missing" && pip install --no-cache-dir -c /tmp/constraints.txt $missing \
 && python3 -c "import lmcache.cuda_ops, lmcache.integration.vllm.lmcache_mp_connector" \
 && rm /tmp/constraints.txt

ARG SAGE_COMMIT=eed55afe8c3213a2e32a7d6aec150fd79d6e49f5
COPY sage-prefill.patch /tmp/sage-prefill.patch
RUN git init -q /tmp/sa && cd /tmp/sa \
 && git fetch -q --depth 1 https://github.com/thu-ml/SageAttention.git "$SAGE_COMMIT" && git checkout -q FETCH_HEAD \
 && sed -i s/c++17/c++20/g setup.py \
 && SP=$(python3 -c "import sysconfig; print(sysconfig.get_paths()['purelib'])") \
 && CPATH=$SP/nvidia/cu13/include TORCH_CUDA_ARCH_LIST=8.0 EXT_PARALLEL=4 NVCC_APPEND_FLAGS=--threads=8 MAX_JOBS=16 \
    pip install --no-cache-dir --no-build-isolation --no-deps . \
 && cd "$SP" && git apply /tmp/sage-prefill.patch \
 && rm -rf /tmp/sa /tmp/sage-prefill.patch && python3 -c "import sageattention"

# DFlash-2 candidate selection must accept every captured draft width.
ARG ADAPTIVE_DFLASH=0
COPY adaptive-dflash.patch /tmp/adaptive-dflash.patch
RUN if [ "$ADAPTIVE_DFLASH" = 1 ]; then \
      cd "$(python3 -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")" \
      && git apply /tmp/adaptive-dflash.patch; \
    fi && rm /tmp/adaptive-dflash.patch

RUN python3 -c "import vllm; print('vllm', vllm.__version__)"
ENTRYPOINT ["vllm", "serve"]
