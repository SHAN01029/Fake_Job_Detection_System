# JobGuard — Job Posting Fraud Detector

A FastAPI web application that uses a trained Logistic Regression model to detect fraudulent job postings.

## Features

- **ML-powered fraud detection** trained on 17,880 real/fake job postings
- **Clean web UI** for submitting job details and viewing risk scores
- **REST API** at `/predict` for programmatic access
- **Health check** endpoint at `/health` for container orchestration
- **Docker-ready** with non-root user and model training on build

## Quick Start

### Local Development

```bash
# 1. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2. Install dependencies (includes kagglehub for training)
pip install -r requirements.txt

# 3. Train the model (generates model.pkl)
python train_model.py

# 4. Run the server
uvicorn app:app --reload --port 8000
```

Open http://localhost:8000 in your browser.

### Docker

```bash
# Build (trains model inside container)
docker build -t jobguard .

# Run
docker run -p 8000:8000 jobguard
```

Open http://localhost:8000

## API Usage

### Predict Fraud

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Data Analyst Intern",
    "company_profile": "We are a fast-growing startup...",
    "description": "Analyze data and build dashboards...",
    "requirements": "Python, SQL, Tableau",
    "employment_type": "Full-time",
    "required_experience": "Entry level",
    "required_education": "Bachelor Degree",
    "telecommuting": 1,
    "has_company_logo": 1,
    "has_questions": 0
  }'
```

Response:
```json
{
  "fraudulent": 0,
  "probability": 0.02
}
```

### Health Check

```bash
curl http://localhost:8000/health
# {"status": "healthy"}
```

## Project Structure

```
.
├── app.py              # FastAPI application
├── train_model.py      # Model training script (downloads data from Kaggle)
├── index.html          # Web UI
├── requirements.txt    # Python dependencies
├── DockerFile          # Docker configuration
├── .gitignore          # Excludes model.pkl, data, secrets
└── README.md           # This file
```

## GitHub Safety

This repository is configured to be **safe for public GitHub deployment**:

1. **`model.pkl` is gitignored** — The trained model is **not committed**. It is generated at build time (via `train_model.py` in the Dockerfile) or locally.
2. **No secrets** — No `.env` files or credentials are tracked.
3. **No raw data** — Training data is downloaded from Kaggle on demand, not stored in the repo.
4. **Pinned dependencies** — All packages in `requirements.txt` have exact versions.

## How It Works

1. **Text Processing**: Job title, company profile, description, and requirements are combined and vectorized using `CountVectorizer` (5000 features, English stop words).
2. **Categorical Encoding**: Employment type, required experience, and education are one-hot encoded.
3. **Numerical Features**: Telecommuting, company logo, and screening questions are passed through.
4. **Model**: Logistic Regression with balanced class weights (fraud is rare ~4% of data).

## Model Performance

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Legitimate (0) | 0.99 | 0.99 | 0.99 |
| Fraudulent (1) | 0.76 | 0.87 | 0.81 |

*Accuracy: 98% on held-out test set (stratified 80/20 split).*

## License

MIT — Free for personal and commercial use.