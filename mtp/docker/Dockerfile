# AngelSpec (MTP drafter training) on top of the same vLLM 0.34 image the server uses,
# so torch / vLLM / CUDA stay identical (torch 2.14 + cu130, aarch64, GB10 sm_121).
FROM vllm/vllm-openai:v0.34.0-aarch64
ARG ANGELSPEC_REF=9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
# AngelSpec's own dependency list minus torch/vllm/transformers (kept from the base image)
RUN pip install "mooncake-transfer-engine==0.3.14" datasets wandb swanlab qwen-vl-utils psutil \
        "numpy<2.4" accelerate pydantic openai-harmony omegaconf "ray[default]" numba pyzmq openai \
        cmake ninja packaging pyarrow
# The base image has no git: the pinned checkout is cloned on the host into ./AngelSpec
# (git clone https://github.com/Tencent/AngelSpec && git -C AngelSpec checkout $ANGELSPEC_REF)
# Mooncake 0.3.14 aarch64 wheels link libcudart.so.12; the base image is CUDA 13. The CUDA 12
# runtime from pip satisfies it (the CUDA 13 driver runs CUDA 12 code; libcuda comes from --gpus).
RUN pip install nvidia-cuda-runtime-cu12
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/nvidia/cuda_runtime/lib:${LD_LIBRARY_PATH}
COPY AngelSpec /opt/AngelSpec
RUN cd /opt/AngelSpec && pip install --no-deps -e .
# Hy-MT3 chat markers (no ':opensource' suffix, unlike the shipped "hy3" template).
# Rendering itself uses the target tokenizer's chat template; these strings only locate
# the assistant span for the loss mask.
COPY hymt3_template.py /opt/AngelSpec/angelspec/data/hymt3_template.py
RUN printf '\nfrom angelspec.data.hymt3_template import register as _hymt3_register\n_hymt3_register(TEMPLATE_REGISTRY, ChatTemplate)\n' >> /opt/AngelSpec/angelspec/data/template.py \
 && python3 -c "from angelspec.data.template import TEMPLATE_REGISTRY as R; print('hy-mt3 template:', R.get('hy-mt3'))"
COPY patch_angelspec.py /opt/patch_angelspec.py
RUN python3 /opt/patch_angelspec.py
ENTRYPOINT []
WORKDIR /opt/AngelSpec
