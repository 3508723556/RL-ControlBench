FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

RUN useradd --create-home --uid 10001 rlcb

COPY pyproject.toml PYPI.md README.md README_EN.md CHANGELOG.md LICENSE CITATION.cff ./
COPY src ./src
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir ".[web,interactive]"

COPY configs ./configs
RUN mkdir -p /work && chown -R rlcb:rlcb /work

USER rlcb
WORKDIR /work

ENTRYPOINT ["rlcb"]
CMD ["--help"]
