
import pandas as pd
import numpy as np
import re
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning imports
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv("sentiment_reviews.csv")

TEXT_COLUMN = "review_text"
LABEL_COLUMN = "sentiment"

print("Dataset Preview:")
print(df.head())

print("\nDataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

# Remove missing values
df = df.dropna(subset=[TEXT_COLUMN, LABEL_COLUMN]).copy()

# Keep only positive and negative reviews
df[LABEL_COLUMN] = df[LABEL_COLUMN].str.strip().str.lower()

df = df[
    df[LABEL_COLUMN].isin(["positive", "negative"])
].copy()

print("\nSentiment Distribution:")
print(df[LABEL_COLUMN].value_counts())


# --------------------------------------------------
# 2. TEXT PREPROCESSING
# --------------------------------------------------

nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def clean_text(text):

    # Convert to lowercase
    text = str(text).lower()

    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)

    # Remove punctuation and numbers
    text = re.sub(r"[^a-z\s]", " ", text)

    # Tokenization
    words = text.split()

    # Remove stopwords and apply lemmatization
    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)


df["cleaned_review"] = df[TEXT_COLUMN].apply(clean_text)

print("\nCleaned Reviews:")
print(df[["review_text", "cleaned_review"]].head())


# --------------------------------------------------
# 3. TF-IDF VECTORIZATION
# --------------------------------------------------

tfidf = TfidfVectorizer(max_features=5000)

X = tfidf.fit_transform(df["cleaned_review"])

y = df[LABEL_COLUMN].map({
    "positive": 1,
    "negative": 0
})

print("\nTF-IDF Shape:", X.shape)


# --------------------------------------------------
# 4. TRAIN TEST SPLIT
# --------------------------------------------------

# A stratified split needs enough examples in each class.
# Small datasets may not support a test split.

if y.value_counts().min() < 2:
    raise ValueError(
        "Need at least 2 positive and 2 negative reviews "
        "to create a stratified train-test split."
    )

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)


# --------------------------------------------------
# 5. TRAIN MODELS
# --------------------------------------------------

nb_model = MultinomialNB()

lr_model = LogisticRegression(max_iter=1000)

# Train Naive Bayes
nb_model.fit(X_train, y_train)

# Train Logistic Regression
lr_model.fit(X_train, y_train)

print("\nBoth Models Trained Successfully!")


# --------------------------------------------------
# 6. MODEL EVALUATION
# --------------------------------------------------

models = {
    "Naive Bayes": nb_model,
    "Logistic Regression": lr_model
}

for name, model in models.items():

    y_pred = model.predict(X_test)

    print("\n--------------------------------")
    print(name)
    print("--------------------------------")

    print("Accuracy:",
          accuracy_score(y_test, y_pred))

    print("Precision:",
          precision_score(y_test, y_pred, zero_division=0))

    print("Recall:",
          recall_score(y_test, y_pred, zero_division=0))

    print("F1 Score:",
          f1_score(y_test, y_pred, zero_division=0))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))


# --------------------------------------------------
# 7. CONFUSION MATRIX
# --------------------------------------------------

for name, model in models.items():

    y_pred = model.predict(X_test)

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    plt.figure(figsize=(5, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"]
    )

    plt.title(name + " Confusion Matrix")
    plt.xlabel("Predicted Sentiment")
    plt.ylabel("Actual Sentiment")

    plt.tight_layout()
    plt.show()


# --------------------------------------------------
# 8. LIVE SENTIMENT PREDICTION
# --------------------------------------------------

def predict_sentiment(review):

    cleaned = clean_text(review)

    vector = tfidf.transform([cleaned])

    nb_prediction = nb_model.predict(vector)[0]

    lr_prediction = lr_model.predict(vector)[0]

    nb_result = (
        "Positive" if nb_prediction == 1 else "Negative"
    )

    lr_result = (
        "Positive" if lr_prediction == 1 else "Negative"
    )

    print("\nReview:", review)

    print("Naive Bayes Prediction:", nb_result)

    print("Logistic Regression Prediction:", lr_result)


# Test custom reviews
predict_sentiment(
    "This product is amazing and I really love it"
)

predict_sentiment(
    "Very bad quality and disappointing product"
)

predict_sentiment(
    "The product is excellent and easy to use"
)

print("\nNLP Sentiment Classification Completed!")
