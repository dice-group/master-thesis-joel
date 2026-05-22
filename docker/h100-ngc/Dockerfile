ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:25.04-py3
FROM ${BASE_IMAGE}

RUN python -m pip install --no-cache-dir \
    'omegaconf>=2.3.0' \
    'hydra-core>1.3,<=1.3.2' \
    'transformers==5.3.0' \
    'tokenizers>=0.22.0' \
    'sentencepiece'

RUN python -m pip install --no-cache-dir --no-deps \
    'datasets==2.20.0' \
    'multiprocess==0.70.17' \
    'xxhash>=3.4.0' \
    'pyarrow-hotfix'
