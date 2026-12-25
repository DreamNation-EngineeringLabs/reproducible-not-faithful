# python:3.12-slim with Python 3.12.16, pinned by digest so that a later build starts from the same image.
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    JAX_PLATFORMS=cpu \
    CUDA_VISIBLE_DEVICES="" \
    HF_HUB_OFFLINE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch first, then remaining pinned CPU dependencies
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
    torch==2.6.0 \
    && pip install \
    numpy==2.2.4 \
    scipy==1.15.2 \
    jax==0.5.3 \
    equinox==0.12.1 \
    optax==0.2.4 \
    sympy==1.13.3 \
    pyyaml==6.0.2 \
    networkx==3.4.2 \
    pytest==8.3.5

RUN useradd --create-home --uid 1000 auditor

COPY --chown=auditor:auditor pyproject.toml /app/pyproject.toml
COPY --chown=auditor:auditor data/cohort_n20.json /app/data/cohort_n20.json
COPY --chown=auditor:auditor data/adjudicated_n20.json /app/data/adjudicated_n20.json
COPY --chown=auditor:auditor data/reclaim_runs_s1.json /app/data/reclaim_runs_s1.json
COPY --chown=auditor:auditor data/auditowl_overlap_s1.json /app/data/auditowl_overlap_s1.json
COPY --chown=auditor:auditor data/docker_runtime_n20.json /app/data/docker_runtime_n20.json
COPY --chown=auditor:auditor data/reclaim_crash_reconciliation.json /app/data/reclaim_crash_reconciliation.json
COPY --chown=auditor:auditor data/cohort_selection.csv /app/data/cohort_selection.csv
COPY --chown=auditor:auditor witnesses/ /app/witnesses/
COPY --chown=auditor:auditor counterfactuals/ /app/counterfactuals/
COPY --chown=auditor:auditor adjudication/ /app/adjudication/
COPY --chown=auditor:auditor scripts/compute_kappa.py /app/scripts/compute_kappa.py
COPY --chown=auditor:auditor scripts/generate_blinded_packets.py /app/scripts/generate_blinded_packets.py
COPY --chown=auditor:auditor scripts/summarize_reclaim_telemetry.py /app/scripts/summarize_reclaim_telemetry.py
COPY --chown=auditor:auditor scripts/run_all_witnesses.sh /app/scripts/run_all_witnesses.sh

RUN chmod +x /app/scripts/run_all_witnesses.sh

USER auditor

CMD ["bash", "scripts/run_all_witnesses.sh"]
