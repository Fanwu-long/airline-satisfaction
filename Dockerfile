# CPU research CLI. No data, credentials, pretrained bundle or old API is baked in.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m pip install --upgrade pip && pip install .
COPY examples/reliability_inputs.csv ./examples/reliability_inputs.csv
USER 10001:10001
ENTRYPOINT ["experience-reliability"]
CMD ["inspect-quality", "--input", "examples/reliability_inputs.csv"]
