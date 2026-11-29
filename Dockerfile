FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m pip install --no-cache-dir .
COPY configs ./configs
COPY tests ./tests
RUN mkdir -p /runs
ENTRYPOINT ["commerceguard"]
CMD ["pipeline", "--profile", "research", "--out", "/runs"]
