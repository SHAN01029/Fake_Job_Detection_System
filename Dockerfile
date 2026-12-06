FROM python:3.12-slim

WORKDIR /app

# Create non-root user
RUN useradd --no-create-home --uid 1000 appuser

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py index.html train_model.py ./

# Train model if not present (allows building without committing model.pkl)
RUN python train_model.py

# Change ownership to non-root user
RUN chown -R appuser:appuser /app

EXPOSE 8000

USER appuser

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]