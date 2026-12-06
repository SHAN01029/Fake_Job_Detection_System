# 🛡️ JobGuard: Fake Job Posting Detection System

JobGuard is a machine learning web application that predicts whether a job posting is **legitimate or fraudulent**.
You paste in the details of a job listing (title, company profile, description, requirements and a few metadata fields), and the app returns a **fraud probability** together with a clear verdict.

It is built with **Scikit-learn** for the model, **FastAPI** for the backend API and a lightweight **HTML/CSS/JavaScript** front end. It can be run locally or inside **Docker**.

---

## 📌 Table of Contents

- [Problem Statement](#-problem-statement)
- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Dataset](#-dataset)
- [How It Works](#-how-it-works)
- [Model Performance](#-model-performance)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [API Reference](#-api-reference)
- [Future Improvements](#-future-improvements)
- [License](#-license)

---

## ❓ Problem Statement

Online job portals are often targeted by scammers who post fake listings to collect personal information or money from job seekers, especially students and freshers.
Checking every posting by hand doesn't scale. This project trains a classifier on real and fake job postings to **flag suspicious listings automatically**, so users can be warned before they apply.

---

## ✨ Features

- **ML-powered fraud detection**: a Logistic Regression pipeline trained on ~17,880 real-world job postings.
- **Probability score**: returns how likely the posting is to be fraudulent, not just a yes/no label.
- **Clean web interface**: a single-page form (`index.html`) with a visual risk meter.
- **REST API**: a `/predict` endpoint for programmatic access from other apps or scripts.
- **Health check**: a `/health` endpoint for monitoring and container orchestration.
- **Handles class imbalance**: fraud is only ~5% of the data, so the model uses balanced class weights and a stratified split.
- **Docker support**: a container setup with a non-root user that retrains the model during the build.
- **Reproducible training**: `train_model.py` downloads the dataset and regenerates `model.pkl` with a single command.

---

## 🧰 Tech Stack

| Layer            | Technology                                       |
|------------------|--------------------------------------------------|
| Language         | Python 3.12                                      |
| Machine Learning | Scikit-learn (CountVectorizer, OneHotEncoder, ColumnTransformer, Pipeline, LogisticRegression) |
| Data Handling    | Pandas, NumPy                                    |
| Backend API      | FastAPI, Uvicorn, Pydantic                       |
| Frontend         | HTML, CSS, Vanilla JavaScript                    |
| Model Storage    | Joblib (`model.pkl`)                             |
| Dataset Access   | KaggleHub                                        |
| Deployment       | Docker                                           |
| Experimentation  | Jupyter Notebook, Matplotlib                     |

---

## 📊 Dataset

- **Name:** [Real or Fake: Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
- **Source:** Kaggle (`shivamb/real-or-fake-fake-jobposting-prediction`)
- **Size:** ~17,880 job postings, of which ~866 are fraudulent (≈ 4.8%)
- **Target column:** `fraudulent` (`0` = legitimate, `1` = fraudulent)

The dataset is **not stored in this repository**. It is downloaded automatically with `kagglehub` when you run the training script or the notebook.

**Features used by the model:**

| Type        | Columns                                                              |
|-------------|----------------------------------------------------------------------|
| Text        | `title`, `company_profile`, `description`, `requirements` (merged into one `text` column) |
| Categorical | `employment_type`, `required_experience`, `required_education`       |
| Binary      | `telecommuting`, `has_company_logo`, `has_questions`                 |

Columns such as `job_id`, `location`, `department`, `salary_range`, `industry`, `function` and `benefits` are dropped.

---

## ⚙️ How It Works

```
 Job posting ──► Preprocessing ──► ColumnTransformer ──► Logistic Regression ──► Fraud probability
```

1. **Text merging**: the title, company profile, description and requirements are combined into a single `text` field. Missing values become empty strings.
2. **Missing values**: empty categorical fields are filled with `"Unknown"`.
3. **Feature engineering** with a `ColumnTransformer`:
   - **Text**: `CountVectorizer` (bag-of-words, top 5,000 terms, English stop words removed)
   - **Categorical**: `OneHotEncoder(handle_unknown="ignore")`, so unseen categories don't break predictions
   - **Binary**: passed through unchanged
4. **Model**: `LogisticRegression(max_iter=1000, class_weight="balanced")`, where the balanced weighting compensates for the small number of fraudulent samples.
5. **Train/test split**: 80/20, **stratified** on the target so both sets keep the same fraud ratio.
6. **Prediction**: the API returns the probability of the fraudulent class. A posting is labelled fraudulent when the probability is **above 0.5**.

The preprocessing and the model are saved together as one Scikit-learn `Pipeline`, so the API sends raw input straight into the pipeline without any separate preprocessing step.

---

## 📈 Model Performance

Results on the held-out test set (3,576 postings, stratified 20% split):

| Class              | Precision | Recall | F1-Score | Support |
|--------------------|-----------|--------|----------|---------|
| Legitimate (0)     | 0.99      | 0.99   | 0.99     | 3,403   |
| Fraudulent (1)     | 0.76      | 0.87   | 0.81     | 173     |
| **Accuracy**       |           |        | **0.98** | 3,576   |
| Macro avg          | 0.88      | 0.93   | 0.90     | 3,576   |

**Interpretation:** because fraud is rare, accuracy alone is misleading. A model that always answered "legitimate" would already score ~95%.
The more useful number is **recall on the fraudulent class: 87%**, which means the model catches most fake postings while keeping false alarms low.

The full exploratory analysis and training steps are in [`P24 Project.ipynb`](P24%20Project.ipynb).

---

## 📁 Project Structure

```
Fake_Job_Detection_System/
├── app.py               # FastAPI app: serves the UI, /predict and /health endpoints
├── train_model.py       # Downloads the dataset, trains the pipeline, saves model.pkl
├── model.pkl            # Pre-trained Scikit-learn pipeline (preprocessing + model)
├── index.html           # Web interface (form + risk meter)
├── P24 Project.ipynb    # Jupyter notebook: data exploration, training and evaluation
├── requirements.txt     # Pinned Python dependencies
├── Dockerfile           # Container definition
├── .dockerignore        # Files excluded from the Docker build context
├── .gitignore           # Files excluded from Git
└── README.md            # Project documentation
```

---

## 🚀 Getting Started

### Prerequisites

- Python **3.10+** (3.12 recommended)
- `pip`
- *(Optional)* Docker

### 1. Clone the repository

```bash
git clone https://github.com/SHAN01029/Fake_Job_Detection_System.git
cd Fake_Job_Detection_System
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. (Optional) Retrain the model

A trained `model.pkl` is already included, so you can skip this step. To retrain from scratch:

```bash
python train_model.py
```

This downloads the dataset from Kaggle, trains the pipeline and overwrites `model.pkl`.

### 5. Start the server

```bash
uvicorn app:app --reload --port 8000
```

Open **http://localhost:8000** in your browser, fill in the job details and click the analyze button.

### Run with Docker

```bash
# Build the image (the model is trained during the build)
docker build -t jobguard .

# Run the container
docker run -p 8000:8000 jobguard
```

Then open **http://localhost:8000**.

---

## 🔌 API Reference

Interactive API docs are generated by FastAPI automatically at **http://localhost:8000/docs** once the server is running.

### `GET /`
Serves the web interface (`index.html`).

### `GET /health`
Shows whether the model is loaded.

```json
{ "status": "healthy" }
```

Returns `503` if the model failed to load.

### `POST /predict`
Predicts whether a job posting is fraudulent.

**Request body**

| Field                 | Type   | Required | Default     | Description                                   |
|-----------------------|--------|----------|-------------|-----------------------------------------------|
| `title`               | string | ✅       | –           | Job title                                     |
| `company_profile`     | string | ❌       | `""`        | Company overview                              |
| `description`         | string | ❌       | `""`        | Job description                               |
| `requirements`        | string | ❌       | `""`        | Skills / qualifications                       |
| `employment_type`     | string | ❌       | `"Unknown"` | e.g. `Full-time`, `Part-time`, `Contract`, `Temporary`, `Other` |
| `required_experience` | string | ❌       | `"Unknown"` | e.g. `Internship`, `Entry level`, `Associate`, `Mid-Senior level`, `Director`, `Executive` |
| `required_education`  | string | ❌       | `"Unknown"` | e.g. `High School or equivalent`, `Bachelor's Degree`, `Master's Degree`, `Doctorate` |
| `telecommuting`       | int    | ❌       | `0`         | `1` if the job is remote, else `0`            |
| `has_company_logo`    | int    | ❌       | `0`         | `1` if the posting has a company logo         |
| `has_questions`       | int    | ❌       | `0`         | `1` if the posting includes screening questions |

**Example request**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Data Analyst Intern",
    "company_profile": "We are a fast-growing analytics startup...",
    "description": "Analyze data and build dashboards for clients.",
    "requirements": "Python, SQL, Tableau",
    "employment_type": "Full-time",
    "required_experience": "Entry level",
    "required_education": "Bachelor'\''s Degree",
    "telecommuting": 1,
    "has_company_logo": 1,
    "has_questions": 0
  }'
```

**Example response**

```json
{
  "fraudulent": 0,
  "probability": 0.02
}
```

| Field         | Description                                             |
|---------------|---------------------------------------------------------|
| `fraudulent`  | `1` if predicted fraudulent (probability > 0.5), else `0` |
| `probability` | Probability (0–1) that the posting is fraudulent         |

---

## 🔮 Future Improvements

- Use **TF-IDF** or transformer embeddings (e.g. BERT) instead of raw word counts
- Compare other models such as Random Forest, XGBoost and Linear SVM
- Tune the decision threshold to trade precision against recall
- Add explainability (e.g. the top words that pushed a posting toward "fraudulent")
- Deploy publicly on a cloud platform (Render, Railway, Hugging Face Spaces)
- Add unit tests and a CI pipeline

---

## ⚠️ Disclaimer

This tool is a machine learning project built for learning purposes. Its predictions are probabilistic and may be wrong, so always verify a job offer through official company channels before sharing personal information or making any payment.

---

## 📄 License

This project is licensed under the **MIT License**. You are free to use, modify and distribute it.

---

## 👤 Author

**Shantanu Soni**
B.Tech CSE (AI & ML), Oriental College of Technology, Bhopal
GitHub: [@SHAN01029](https://github.com/SHAN01029)

⭐ If you found this project useful, consider giving it a star!
