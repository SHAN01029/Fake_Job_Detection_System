# Fake_Job_Detection_System
A Machine Learning-based Fake Job Detection system that analyzes job postings and predicts whether they are fraudulent or legitimate using Natural Language Processing (NLP) and classification techniques.

# Fake Job Detection Using Machine Learning

A machine learning project that identifies potentially fraudulent job postings by analyzing the text and structured attributes of a job listing. The project combines Natural Language Processing (NLP), feature preprocessing, and Logistic Regression to classify job postings as **fraudulent** or **legitimate**.

It also includes a web interface and a FastAPI backend, allowing users to submit job details and receive a prediction with an estimated fraud probability.

> **Note:** This model provides an automated prediction, not a guarantee that a job posting or employer is genuine. Always verify recruiters and companies independently.

---

## Table of Contents

- [Project Overview](#project-overview)
- [How It Works](#how-it-works)
- [Features](#features)
- [Machine Learning Workflow](#machine-learning-workflow)
- [Technology Stack](#technology-stack)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Run the Application](#run-the-application)
- [Using the Web Application](#using-the-web-application)
- [API Reference](#api-reference)
- [Model Evaluation](#model-evaluation)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Disclaimer](#disclaimer)

---

## Project Overview

Online recruitment platforms make it easier for candidates to find employment opportunities, but fraudulent job advertisements can expose job seekers to scams, misleading offers, and misuse of personal information.

This project explores how machine learning can help identify suspicious job postings. It uses information supplied in a job listing—such as its title, company profile, description, requirements, employment type, experience level, and education requirements—to estimate whether the listing belongs to the fraudulent class.

The trained model is integrated into a lightweight web application. Users enter the job information through the interface, the frontend sends it to the FastAPI backend, and the backend returns the model's prediction.

## How It Works

The application follows this flow:

1. **Job details are entered:** The user provides the job title, company profile, description, requirements, and other listing attributes.
2. **The frontend sends a request:** JavaScript converts the form data into JSON and sends it to the `/predict` API endpoint.
3. **The backend prepares the input:** FastAPI receives and validates the submitted fields. The text fields are combined into a single text feature.
4. **The model processes the listing:** The saved machine learning pipeline applies the same preprocessing steps used during training and generates a prediction probability.
5. **The result is displayed:** The interface shows whether the model flagged the posting as potentially fraudulent, along with the estimated fraud probability.

## Features

- **Job text analysis:** Combines the job title, company profile, description, and requirements for text-based classification.
- **Structured feature analysis:** Uses employment type, required experience, required education, remote-work status, company-logo availability, and screening-question availability.
- **NLP preprocessing:** Uses `CountVectorizer` to convert job-posting text into numerical features.
- **Categorical encoding:** Uses `OneHotEncoder` to process categorical job attributes.
- **Machine learning classification:** Uses Logistic Regression with balanced class weights.
- **Probability output:** Returns the model's estimated probability for the fraudulent class.
- **Web interface:** Provides a responsive HTML, CSS, and JavaScript form.
- **REST API:** Uses FastAPI to connect the frontend with the trained model.

## Machine Learning Workflow

The model development process is documented in the Jupyter Notebook `P24 Project.ipynb`.

### 1. Data Loading

The project loads the `fake_job_postings.csv` dataset using KaggleHub and Pandas.

Dataset source: [Real or Fake: Fake Job Posting Prediction – Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)

### 2. Text Feature Preparation

The following text columns are combined into one feature named `text`:

- `title`
- `company_profile`
- `description`
- `requirements`

Missing text values are filled with empty strings before combining the columns.

### 3. Feature Selection and Cleaning

The notebook removes columns not used in the final model input, including fields such as job ID, location, industry, department, benefits, and salary range.

Missing values in the categorical columns are replaced with `Unknown`.

### 4. Input and Target Definition

The model uses the combined text feature and the following structured attributes:

| Feature | Description |
|---|---|
| `text` | Combined job title, company profile, description, and requirements |
| `employment_type` | Type of employment offered |
| `required_experience` | Experience level required |
| `required_education` | Education level required |
| `telecommuting` | Whether the listing indicates remote work |
| `has_company_logo` | Whether a company logo is provided |
| `has_questions` | Whether screening questions are included |

The target column is `fraudulent`, which represents the class the model learns to predict.

### 5. Train-Test Split

The dataset is divided into:

- **80% training data**
- **20% testing data**

The notebook uses `train_test_split` with `random_state=42` and `stratify=y`. Stratification helps preserve the target-class proportions in both subsets.

### 6. Preprocessing

A Scikit-learn `ColumnTransformer` applies a different transformation to each feature group:

| Feature group | Transformation | Purpose |
|---|---|---|
| Text | `CountVectorizer(max_features=5000, stop_words='english')` | Converts text into numerical word-count features |
| Categorical | `OneHotEncoder(handle_unknown='ignore')` | Encodes categorical values and handles unseen categories |
| Numerical/binary | Passthrough | Keeps the three binary attributes in their existing form |

### 7. Model Training

The preprocessing steps and classifier are combined into a single Scikit-learn Pipeline.

The classifier is:

- **Algorithm:** Logistic Regression
- **Maximum iterations:** 1000
- **Class weighting:** `balanced`
- **Random state:** 42

Using `class_weight='balanced'` helps account for differences in the number of examples belonging to each target class.

### 8. Evaluation and Model Saving

The notebook generates predictions on the test set and evaluates them using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

The trained pipeline is saved as `model.pkl` using Joblib. Saving the complete pipeline preserves the preprocessing and classification steps together.

---

## Technology Stack

| Technology | Usage |
|---|---|
| Python | Main programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Scikit-learn | Preprocessing, model training, and evaluation |
| CountVectorizer | Text vectorization |
| Logistic Regression | Classification algorithm |
| Joblib | Saving and loading the trained model |
| FastAPI | Backend REST API |
| Uvicorn | Running the FastAPI application |
| HTML | Web page structure |
| CSS | Web page styling and responsive layout |
| JavaScript | Form handling and API communication |
| Jupyter Notebook | Model development and experimentation |
| KaggleHub | Loading the dataset from Kaggle |

---

## Dataset

This project uses the **Real or Fake: Fake Job Posting Prediction** dataset.

- Dataset file: `fake_job_postings.csv`
- Source: Kaggle
- Target column: `fraudulent`

The notebook uses KaggleHub to load the dataset. The dataset is not required to run the already-trained web application if `model.pkl` is available.

Please refer to the dataset page for its original description, terms, and licensing information.

---

## Project Structure

```text
Fake-Job-Detection/
│
├── app.py                 # FastAPI backend and prediction endpoint
├── index.html             # Frontend web interface
├── model.pkl              # Trained Scikit-learn pipeline
├── P24 Project.ipynb      # Data preparation, training and evaluation
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

The application expects `app.py`, `index.html`, and `model.pkl` to be available in the same working directory.

---

## Installation and Setup

### Prerequisites

- Python installed on your system
- pip package manager
- Git (optional, for cloning the repository)

### 1. Clone the Repository

```bash
git clone <your-repository-url>
```

Move into the project directory:

```bash
cd Fake-Job-Detection
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Activate it on macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

The repository's `requirements.txt` lists FastAPI, Uvicorn, Pandas, Joblib, and Scikit-learn.

**Compatibility note:** The saved model was created with Scikit-learn. Use a compatible Scikit-learn version when loading `model.pkl`; loading models across different Scikit-learn versions is not guaranteed to work. The current dependency file specifies `scikit-learn==1.9.1`.

---

## Run the Application

Start the FastAPI server from the project directory:

```bash
uvicorn app:app --reload
```

Once the server starts, open the application in your browser:

```text
http://127.0.0.1:8000
```

FastAPI's interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

---

## Using the Web Application

1. Open the application in your browser.
2. Enter the **job title** (required).
3. Add the company profile, job description, and requirements.
4. Select the employment type, required experience, and required education.
5. Select the applicable additional listing details:
   - Remote / telecommuting
   - Company logo provided
   - Screening questions included
6. Click **Analyze job posting**.
7. Review the prediction and the displayed fraud probability.

The probability is the model's estimated probability for the fraudulent class. It should not be interpreted as a guarantee or as a verified risk score.

---

## API Reference

### `GET /`

Returns the `index.html` frontend.

### `POST /predict`

Accepts job-posting details as a JSON request and returns a prediction.

#### Example Request

```json
{
  "title": "Data Analyst Intern",
  "company_profile": "A company providing data analytics services.",
  "description": "Looking for an intern to assist with data analysis.",
  "requirements": "Python, SQL and analytical skills.",
  "employment_type": "Full-time",
  "required_experience": "Internship",
  "required_education": "Bachelor's Degree",
  "telecommuting": 0,
  "has_company_logo": 1,
  "has_questions": 1
}
```

#### Example Response

```json
{
  "fradulent": 0,
  "probability": 0.12
}
```

The response contains:

| Field | Meaning |
|---|---|
| `fradulent` | Binary prediction: `1` indicates the model flagged the posting as fraudulent; `0` indicates it did not |
| `probability` | Estimated probability for the fraudulent class, rounded to two decimal places |

**Implementation note:** The API response currently uses the key `fradulent` (with this spelling) to match the existing backend implementation.

---

## Model Evaluation

The notebook evaluates the model on the held-out test set using Scikit-learn's `classification_report` and `confusion_matrix`.

The evaluation includes:

- **Accuracy:** Overall proportion of correct predictions.
- **Precision:** How many postings predicted as fraudulent were actually fraudulent.
- **Recall:** How many actual fraudulent postings were identified.
- **F1-score:** Harmonic mean of precision and recall.
- **Confusion matrix:** Breakdown of correct and incorrect predictions for each class.

Actual evaluation values should be taken from the output of the notebook. They are intentionally not stated here because fixed metric values are not documented in the project files.

---

## Limitations

- The model's predictions depend on the patterns present in its training dataset.
- Unusual, incomplete, or misleading job descriptions may affect prediction quality.
- A low fraud probability does not prove that a job posting is legitimate.
- The model does not independently verify company registration, recruiter identity, website authenticity, or payment requests.
- Predictions may be affected by differences between the training data and real-world job postings.
- The saved model may require a compatible Scikit-learn version to load correctly.

## Future Improvements

Possible directions for extending the project include:

- Experimenting with TF-IDF and other NLP feature extraction methods.
- Comparing Logistic Regression with other classification algorithms.
- Performing hyperparameter tuning and cross-validation.
- Improving model evaluation for the minority fraud class.
- Adding explainability to show which features influence predictions.
- Adding input validation and more detailed API error handling.
- Deploying the application to a cloud platform.
- Building a larger test suite for backend and frontend functionality.

---

## Disclaimer

This project is developed for educational and research purposes to demonstrate the application of Machine Learning and NLP in fraudulent job-posting detection.

The predictions are generated by a trained classification model and may be incorrect. Do not rely solely on this application when deciding whether to apply for a job, share personal information, or make payments. Verify the employer and recruitment process through trusted sources.

---

## Author

**Shantanu Soni**

If you find this project useful, consider giving the repository a ⭐ on GitHub.
