import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent


def build_pipeline():
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    C=5.0,
                    random_state=42,
                ),
            ),
        ]
    )


def main():
    with (BASE_DIR / "intents.json").open(encoding="utf-8") as file:
        dataset = json.load(file)

    texts = []
    labels = []

    for intent in dataset["intents"]:
        for pattern in intent["patterns"]:
            texts.append(pattern)
            labels.append(intent["tag"])

    # Split before fitting TF-IDF to prevent vocabulary leakage.
    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=42,
    )

    evaluation_model = build_pipeline()
    evaluation_model.fit(x_train, y_train)

    predictions = evaluation_model.predict(x_test)

    print("Evaluation on the held-out starter examples:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    # After evaluation, train the application model on all starter examples.
    final_model = build_pipeline()
    final_model.fit(texts, labels)

    model_path = BASE_DIR / "intent_model.joblib"
    joblib.dump(final_model, model_path)

    print(f"Saved model to: {model_path}")
    print(f"Training examples: {len(texts)}")
    print(f"Intent categories: {len(set(labels))}")


if __name__ == "__main__":
    main()