# Pinned base image: Python 3.11.9 on Debian bookworm slim.
FROM python:3.11.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app
COPY requirements-dev.txt .
RUN pip install --require-hashes -r requirements-dev.txt

COPY pyproject.toml ./
COPY src ./src
COPY data ./data
COPY tests ./tests

RUN useradd --create-home runner && chown -R runner /app
USER runner

# Test suite first; the demo run only happens if every invariant test passes.
CMD ["sh", "-c", "python -m pytest && python -m voiceguard run --calls 3000 --seed 7 --split holdout --out /app/out"]
