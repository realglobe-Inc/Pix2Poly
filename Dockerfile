FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

WORKDIR /app

RUN apt-get update && apt-get install -y \
    git \
    ca-certificates \
    wget \
    gcc \
    g++ \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# condaを手動インストール
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh && \
    bash miniconda.sh -b -p /opt/conda && \
    rm miniconda.sh

ENV PATH="/opt/conda/bin:$PATH"

RUN conda clean -afy
RUN conda tos accept

SHELL ["/bin/bash", "--login", "-c"]
RUN conda init bash

# 依存環境を先に構築し、ソース変更時もキャッシュを利用する。
COPY enviroment.yml ./
RUN conda env create -f /app/enviroment.yml && conda clean -afy

# submodule 内のローカルソースと独自スクリプトを使用する。
COPY . ./

CMD ["/bin/bash", "--login"]
