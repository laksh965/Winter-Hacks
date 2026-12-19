# Build from the slipsense/ folder:
#   docker build --platform linux/amd64 -f inference/Dockerfile -t slipsense-predict .
FROM public.ecr.aws/lambda/python:3.12

RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --upgrade numpy pillow typing_extensions

# Bake DINOv2 code + ViT-B/14 weights into the image (no GitHub access needed at runtime).
ENV TORCH_HOME=/opt/torch
RUN python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')"
ENV DINOV2_REPO=/opt/torch/hub/facebookresearch_dinov2_main

COPY model/wcamnet.py model/data.py inference/predictor.py inference/app.py ${LAMBDA_TASK_ROOT}/
COPY collector/lambda_function.py ${LAMBDA_TASK_ROOT}/collector.py

CMD ["app.handler"]
