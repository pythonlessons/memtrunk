# syntax=docker/dockerfile:1
# MemTrunk embedder: the standalone embedding + reranking service as its own
# independently-built, independently-deployed image, alongside memory/ in the memtrunk
# repository. No memory code, no database — just `python -m embedder_service` serving
# POST /embed, POST /rerank, GET /healthz, GET /logs[/stream].
#
# Built from THIS embedder/ tree and its own hash-locked requirements.lock, whose
# fastembed/onnxruntime/tokenizers pins keep the models, the int8 custom registration,
# and every measured benchmark number byte-identical.
# Deployable on its own schedule next to the memory service or on any stronger box —
# the memory service just points MEMORY_EMBEDDER_URL at it.
#
# GPU note (e.g. a GPU box for fast inference): onnxruntime in the lock is the
# CPU wheel. For CUDA, build with
#   --build-arg EXTRA_PIP="onnxruntime-gpu[cuda,cudnn] --extra-index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/pypi/simple/"
# run with `--gpus all` under the NVIDIA container toolkit, and set
# MEMORY_ONNX_CUDA=1 — the service falls back to CPU per-node when a kernel has no
# CUDA implementation, and falls back entirely (with a logged warning) when the
# CUDA libraries are absent, so the same image stays safe on CPU hosts. The
# [cuda,cudnn] extra matters: this image is bare python:3.14-slim (no CUDA base
# image), and onnxruntime-gpu only vendors its own CUDA/cuDNN runtime libs when
# that extra is requested. The RUN step below also uninstalls the CPU
# `onnxruntime` package first when swapping in the GPU wheel: the two PyPI
# distributions both install a top-level `onnxruntime` module, and upstream
# docs are explicit that only one may be installed in an environment at a time.
#
# The --extra-index-url matters too: plain `onnxruntime-gpu[cuda,cudnn]` off default PyPI
# resolves to 1.28.0, which requires CUDA 13.*/cuDNN 9.* — too new for most currently
# deployed drivers — and fails to load libonnxruntime_providers_cuda.so at all. The index
# above pins the CUDA-12 build instead. If a future onnxruntime bump moves the default again, the
# container's own startup log names the exact fix (a
# "Failed to create CUDAExecutionProvider... If you are using CUDA 12.x,
# install onnxruntime-gpu via ..." warning) — trust that over this comment.
#
# The ldconfig step below matters too, same verification: even with the right
# CUDA major version installed, onnxruntime-gpu did NOT auto-discover the
# sibling nvidia-*-cu12 pip packages' bundled .so files — they land under
# site-packages/.../nvidia/<name>/lib/, never on the default linker search
# path, so the CUDA execution provider still failed to load until those dirs
# were registered. Harmless on the default CPU-only build: find matches
# nothing when the GPU extra was never installed.

FROM python:3.14-slim AS runtime
WORKDIR /app
# The lockfile is copied alone, ahead of the source. A source-only change then keeps
# the dependency layer cached.
COPY requirements.lock /app/requirements.lock
# Same supply-chain posture as the memory image: hash-verified third-party
# deps, then the local package with --no-deps (deps already satisfied above).
RUN pip install --no-cache-dir --require-hashes -r /app/requirements.lock
COPY . /app/
# pip check guards the --no-deps install against a pyproject dep added without a lock regen.
RUN pip install --no-cache-dir --no-deps -e /app \
    && pip check
ARG EXTRA_PIP=""
RUN if [ -n "$EXTRA_PIP" ]; then \
        case "$EXTRA_PIP" in \
            *onnxruntime-gpu*) pip uninstall -y onnxruntime ;; \
        esac; \
        pip install --no-cache-dir $EXTRA_PIP; \
        find /usr/local/lib -path '*/nvidia/*/lib' -type d >> /etc/ld.so.conf.d/nvidia-cuda.conf; \
        ldconfig; \
    fi

# Unprivileged, like the memory image; /data holds only the model cache here.
# /data is pre-created app-owned so a FRESH named volume initializes writable for
# uid 10001 (Docker seeds new named volumes from the image path, ownership
# included) — without this the first model download dies on Permission denied and
# the service reports healthy=false forever.
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app \
    && mkdir -p /data/model-cache && chown -R app /data

ENV HOST=0.0.0.0 \
    EMBEDDER_SERVICE_PORT=8082 \
    MEMORY_EMBEDDING_PROVIDER=onnx \
    FASTEMBED_CACHE_PATH=/data/model-cache \
    HF_HOME=/data/model-cache/hf
VOLUME ["/data"]
EXPOSE 8082

# The embedder loads its models before it listens, and the first start downloads them.
HEALTHCHECK --interval=10s --timeout=3s --start-period=600s --retries=5 \
    CMD ["python", "-c", "import sys,json,urllib.request; sys.exit(0 if json.load(urllib.request.urlopen('http://127.0.0.1:8082/healthz', timeout=2)).get('embedder') else 1)"]

USER app
CMD ["python", "-m", "embedder_service"]
