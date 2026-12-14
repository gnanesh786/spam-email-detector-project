"""Explore the dataset, train 3 classifiers, compare them and save everything.

Usage:  python train_model.py
Reads:  data/spam.csv  (Kaggle: Category, Message)   or   data/spam.tsv  (UCI: label<TAB>message)
Writes: model/models.joblib  and  model/results.json
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

BASE = Path(__file__).parent
MODEL_DIR = BASE / "model"


def read_any(path: Path) -> pd.DataFrame:
    sep = "\t" if path.suffix == ".tsv" else ","
    for enc in ("utf-8", "latin-1"):
        try:
            if path.suffix == ".tsv":
                return pd.read_csv(path, sep=sep, header=None, names=["Category", "Message"], encoding=enc)
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"Could not read {path}")


def load_data():
    path = next((p for p in (BASE / "data" / "spam.csv", BASE / "data" / "spam.tsv") if p.exists()), None)
    if path is None:
        raise SystemExit("Put spam.csv (or spam.tsv) inside the data/ folder.")
    df = read_any(path).rename(columns={"v1": "Category", "v2": "Message"})
    df = df[["Category", "Message"]].dropna()
    df["Category"] = df["Category"].astype(str).str.strip().str.lower()
    df = df[df["Category"].isin(["ham", "spam"])]
    total = len(df)
    df = df.drop_duplicates().reset_index(drop=True)  # duplicates would leak between train and test
    df["label"] = (df["Category"] == "spam").astype(int)
    return df, path.name, total - len(df)


def top_words(texts, n=15):
    cv = CountVectorizer(stop_words="english", lowercase=True)
    counts = np.asarray(cv.fit_transform(texts).sum(axis=0)).ravel()
    idx = counts.argsort()[::-1][:n]
    names = cv.get_feature_names_out()
    return [{"word": names[i], "count": int(counts[i])} for i in idx]


def explore(df, source, dups):
    df = df.assign(chars=df["Message"].str.len(), words=df["Message"].str.split().str.len())
    spam, ham = df[df.label == 1], df[df.label == 0]
    edges = [0, 40, 80, 120, 160, 200, 300, 10_000]
    labels = ["0-40", "41-80", "81-120", "121-160", "161-200", "201-300", "300+"]
    def hist(s):
        c = pd.cut(s["chars"], bins=edges, labels=labels, include_lowest=True).value_counts().reindex(labels)
        return [int(v) for v in c]
    stat = lambda s: {"mean_chars": round(s.chars.mean(), 1), "median_chars": float(s.chars.median()),
                      "mean_words": round(s.words.mean(), 1), "max_chars": int(s.chars.max())}
    return {
        "source": source, "total": len(df), "duplicates_removed": dups,
        "spam": len(spam), "ham": len(ham), "spam_ratio": round(len(spam) / len(df) * 100, 1),
        "length": {"spam": stat(spam), "ham": stat(ham), "bins": labels,
                   "spam_hist": hist(spam), "ham_hist": hist(ham)},
        "top_spam": top_words(spam["Message"]), "top_ham": top_words(ham["Message"]),
    }


def make_models():
    tfidf = lambda: TfidfVectorizer(lowercase=True, stop_words="english")
    return {
        "lr":  ("Logistic Regression", LogisticRegression(max_iter=1000)),
        "svm": ("Support Vector Machine", CalibratedClassifierCV(SVC(kernel="linear", random_state=42), ensemble=False)),
        "xgb": ("XGBoost", XGBClassifier(n_estimators=100, max_depth=10, learning_rate=0.1, random_state=42)),
    }, tfidf


def main():
    df, source, dups = load_data()
    eda = explore(df, source, dups)
    print(f"{source}: {eda['total']} unique messages, {eda['spam_ratio']}% spam ({dups} duplicates removed)")

    X_train, X_test, y_train, y_test = train_test_split(
        df["Message"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])

    specs, tfidf = make_models()
    fitted, rows = {}, []
    for key, (name, clf) in specs.items():
        pipe = Pipeline([("tfidf", tfidf()), ("clf", clf)])
        t0 = time.perf_counter(); pipe.fit(X_train, y_train); train_s = time.perf_counter() - t0
        t0 = time.perf_counter(); pred = pipe.predict(X_test); pred_s = time.perf_counter() - t0
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        rows.append({
            "key": key, "name": name,
            "accuracy": round(accuracy_score(y_test, pred) * 100, 2),
            "precision": round(precision_score(y_test, pred) * 100, 2),
            "recall": round(recall_score(y_test, pred) * 100, 2),
            "f1": round(f1_score(y_test, pred) * 100, 2),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "train_s": round(train_s, 2), "ms_per_msg": round(pred_s / len(X_test) * 1000, 3),
        })
        fitted[key] = pipe
        print(f"{name:24s} acc={rows[-1]['accuracy']}  prec={rows[-1]['precision']}  rec={rows[-1]['recall']}  f1={rows[-1]['f1']}")

    best = max(rows, key=lambda r: (r["f1"], r["precision"]))["key"]
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(fitted, MODEL_DIR / "models.joblib")
    (MODEL_DIR / "results.json").write_text(json.dumps(
        {"eda": eda, "models": rows, "best": best, "test_size": int(len(X_test))}, indent=2))
    print(f"\nBest model (by F1): {best}\nSaved to {MODEL_DIR}")


if __name__ == "__main__":
    main()
