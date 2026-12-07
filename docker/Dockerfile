ARG BASE_IMAGE=docker.io/rocm/pytorch@sha256:4449f856653602317e4101a76fce599c7fcd58ccec2e539951fce5f73083179e
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG ENGINES=swift,trl,easydistill
ARG PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple
# setuptools>=77.0.3 is required because setup_envs.py installs with --no-build-isolation
RUN python3 -m pip install --no-cache-dir --index-url "${PIP_INDEX_URL}" "setuptools>=77.0.3,<80" wheel
WORKDIR /opt/refina
COPY . /opt/refina
RUN PIP_NO_CACHE_DIR=1 python3 scripts/setup_envs.py --profile rocm714 --engines "${ENGINES}" \
      --core-dir .venvs/core --index-url "${PIP_INDEX_URL}" \
    && for env in .venvs/*/; do name=$(basename "$env"); "$env/bin/python" -m pip freeze --all > ".distill/freeze-$name.txt"; done
ENV REFINA_ENVS_ROOT=/opt/refina/.venvs \
    PATH=/opt/refina/.venvs/core/bin:${PATH} \
    HF_ENDPOINT=https://hf-mirror.com \
    HF_HUB_DISABLE_XET=1 \
    USE_HUB_KERNELS=NO \
    PYTHONUNBUFFERED=1
# These change on every commit; declared before a RUN they would invalidate its cache.
ARG VCS_REF=unknown
ARG IMAGE_VERSION=dev
LABEL org.opencontainers.image.title="refina" \
      org.opencontainers.image.source="https://github.com/AMD-AIM/Refina" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.version="${IMAGE_VERSION}" \
      org.opencontainers.image.base.name="${BASE_IMAGE}" \
      io.amd.rocm.arch="gfx1100" \
      refina.gpu-mode="single-gpu"
ENTRYPOINT ["refina"]
CMD ["--help"]
