FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -e ".[dev]"
COPY . .
EXPOSE 8501
# default: offline demo pipeline, then the dashboard on its artefacts
CMD ["sh", "-c", "python -m fcs.pipeline --config configs/smoke.yaml && FCS_REPORTS=reports_smoke streamlit run app/streamlit_app.py --server.address 0.0.0.0"]
