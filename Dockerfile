FROM python:3.13-slim

WORKDIR /app

# Install system dependencies for xgboost / scientific stack
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY configs/ configs/
COPY src/ src/
COPY evals/ evals/
COPY data/.gitkeep data/.gitkeep

# Download dataset and train the best model at build time so the container boots ready to serve
RUN python -m src.download_data && python -m src.train

EXPOSE 8501

CMD ["streamlit", "run", "src/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
