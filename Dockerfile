FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ARG GNINA_VERSION=1.3.2
ARG GNINA_URL=https://github.com/gnina/gnina/releases/download/v1.3.2/gnina.1.3.2.cuda12.8
ARG GNINA_SHA256=714ef2928a22c7b20680ccfeade3c2a652a4e452a1f64343da541434528ed9cd

ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/venv/bin:/usr/local/bin:${PATH} \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgl1 \
        libgomp1 \
        libxext6 \
        libxrender1 \
        python3 \
        python3-pip \
        python3-venv \
        tini \
    && rm -rf /var/lib/apt/lists/*

RUN curl --fail --location --retry 5 --retry-delay 5 \
        --output /usr/local/bin/gnina "${GNINA_URL}" \
    && echo "${GNINA_SHA256}  /usr/local/bin/gnina" | sha256sum --check - \
    && chmod 0755 /usr/local/bin/gnina

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN python3 -m venv /opt/venv \
    && python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install --requirement /app/requirements.txt

COPY gnina_run_parallel.py /usr/local/bin/gnina-run-parallel
RUN chmod 0755 /usr/local/bin/gnina-run-parallel

WORKDIR /work
ENTRYPOINT ["/usr/bin/tini", "--", "gnina-run-parallel"]
CMD ["--help"]
