FROM python:3.12-slim-bookworm AS base

FROM base AS builder
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-install-project --no-dev
ENV PATH="/app/.venv/bin:$PATH"
RUN python -c "import torch; from torchvision.models import resnet50, ResNet50_Weights; model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1, progress=False); torch.save(model.state_dict(), 'resnet50_model.pth')"
COPY src ./src

FROM builder AS test
RUN uv sync --locked --group dev
COPY tests ./tests
RUN python -m pytest -q

FROM base AS runtime
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY --from=builder /app/resnet50_model.pth /app/resnet50_model.pth
ENV PATH="/app/.venv/bin:$PATH" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
CMD ["python", "src/main.py"]
