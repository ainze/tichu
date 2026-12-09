# syntax=docker/dockerfile:1
# CPU-only job-runner image for long CPU jobs on the Unraid box (evals,
# seat-swap A/B matches, belief-search tests). See docs/unraid-jobs.md.
#
# This image holds the RUNTIME ONLY (Python + CPU torch + the third-party
# deps). The repo code is NOT baked in: scripts/remote_job.py ships a snapshot
# of the working tree with every job and mounts it at /work, so testing a
# branch never needs a rebuild. Data (exports, pools) is mounted at /work/data
# and each job's own output dir at /work/out.
#
# Pins match the desktop that trains and exports the models, so a TorchScript
# export loads with no version skew and CPU results are comparable. Bump them
# together with the desktop (and IMAGE_TAG in scripts/remote_job.py).

ARG PYTHON_VERSION=3.15

# ---- builder: zstandard ships no wheel for this Python yet, so compile it ----
FROM python:${PYTHON_VERSION}-slim AS builder
ARG TORCH_VERSION=2.15.0
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH="/opt/venv/bin:$PATH"
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venv \
 && pip install "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu \
 && pip install \
      "numpy==2.5.5" \
      "pandas==3.1.1" \
      "pyarrow==26.0.1" \
      "pyyaml==6.0.4" \
      "tqdm==4.70.1" \
      "trueskill==0.4.5" \
      "zstandard==0.25.0" \
      "pytest>=8.0" \
      "hypothesis>=6.0"

# ---- runtime -----------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim
COPY --from=builder /opt/venv /opt/venv
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    # The code snapshot is mounted at /work: `python -m scripts.<name>` and
    # `import tichu_*` both resolve without a pip install.
    PYTHONPATH="/work/src:/work" \
    # Eval workers are processes; one BLAS thread each avoids oversubscribing
    # the 16 hardware threads. Most scripts call torch.set_num_threads(1)
    # themselves; the env covers the ones that don't.
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

COPY entry.sh /usr/local/bin/tichu-job
# Strip CRs in case a Windows checkout converted line endings.
RUN sed -i 's/\r$//' /usr/local/bin/tichu-job && chmod 0755 /usr/local/bin/tichu-job

WORKDIR /work
ENTRYPOINT ["/usr/local/bin/tichu-job"]
CMD ["python", "-c", "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__)"]
