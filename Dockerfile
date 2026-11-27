FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# 개발에 필요한 기본 패키지
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash \
        git \
        curl \
        ca-certificates \
        build-essential \
        x11-apps \
        python3-tk \
    && rm -rf /var/lib/apt/lists/*

# TensorFlow + pip CUDA dependencies
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir "tensorflow[and-cuda]"

COPY requirements.txt /tmp/requirements.txt

RUN pip install --no-cache-dir -r /tmp/requirements.txt

# pip로 설치된 NVIDIA CUDA/cuDNN 라이브러리를
# 시스템 linker가 찾을 수 있도록 등록
RUN python3 -c "\
import pathlib, nvidia; \
base = pathlib.Path(nvidia.__file__).parent; \
paths = [str(p) for p in base.glob('*/lib') if p.is_dir()]; \
open('/etc/ld.so.conf.d/nvidia-pip.conf', 'w').write('\n'.join(paths) + '\n')" \
    && ldconfig

WORKDIR /workspace

CMD ["/bin/bash"]