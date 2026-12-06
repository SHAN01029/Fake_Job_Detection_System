#!/usr/bin/env python
"""
Train the fraud detection model and save as model.pkl
Run this script to generate the model file locally or during Docker build.
"""
import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression


def load_data():
    """Load the fake job postings dataset from Kaggle."""
    file_path = "fake_job_postings.csv"
    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        "shivamb/real-or-fake-fake-jobposting-prediction",
        file_path,
    )
    return df


def preprocess(df):
    """Preprocess the dataframe: combine text, drop columns, fill missing."""
    # Combine text columns
    df['text'] = (
        df['title'].fillna('') + ' ' +
        df['company_profile'].fillna('') + ' ' +
        df['description'].fillna('') + ' ' +
        df['requirements'].fillna('')
    )

    # Drop unused columns
    drop_cols = [
        'function', 'job_id', 'salary_range', 'industry',
        'company_profile', 'description', 'department',
        'location', 'requirements', 'title', 'benefits'
    ]
    df = df.drop(columns=drop_cols, errors='ignore')

    # Fill missing categorical values
    cat_cols = ['employment_type', 'required_experience', 'required_education']
    for col in cat_cols:
        df[col] = df[col].fillna('Unknown')

    return df


def train_model(df):
    """Train the logistic regression pipeline."""
    num_cols = ['telecommuting', 'has_company_logo', 'has_questions']
    cat_cols = ['employment_type', 'required_experience', 'required_education']

    X = df[['text'] + num_cols + cat_cols]
    y = df['fraudulent']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    processor = ColumnTransformer(
        transformers=[
            ('text', CountVectorizer(max_features=5000, stop_words='english'), 'text'),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
            ('num', 'passthrough', num_cols)
        ]
    )

    model = Pipeline(steps=[
        ('preprocessor', processor),
        ('cls', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))
    ])

    model.fit(X_train, y_train)
    return model


def main():
    print("Loading data from Kaggle...")
    df = load_data()
    print(f"Loaded {len(df)} rows")

    print("Preprocessing...")
    df = preprocess(df)

    print("Training model...")
    model = train_model(df)

    print("Saving model to model.pkl...")
    joblib.dump(model, 'model.pkl')
    print("Done! Model saved as model.pkl")


if __name__ == "__main__":
    main()