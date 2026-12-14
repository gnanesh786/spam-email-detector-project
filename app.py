"""Flask web app: spam checker + dataset analysis + classifier comparison.

Run:  python app.py   then open http://127.0.0.1:5000
"""
import json
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request

BASE = Path(__file__).parent
MODEL_DIR = BASE / "model"

if not (MODEL_DIR / "models.joblib").exists():
    raise SystemExit("Models not found. Run  python train_model.py  first.")

app = Flask(__name__)
MODELS = joblib.load(MODEL_DIR / "models.joblib")
RESULTS = json.loads((MODEL_DIR / "results.json").read_text())
NAMES = {m["key"]: m["name"] for m in RESULTS["models"]}

# Logistic Regression coefficients are used to explain *why* a message looks spammy.
_lr = MODELS["lr"]
_tfidf, _coef = _lr.named_steps["tfidf"], _lr.named_steps["clf"].coef_[0]
_features = _tfidf.get_feature_names_out()


def spam_signals(text, top_n=6):
    contrib = _tfidf.transform([text]).multiply(_coef).tocoo()
    pairs = sorted(zip(contrib.data, contrib.col), reverse=True)
    return [_features[c] for score, c in pairs[:top_n] if score > 0]


@app.get("/")
def index():
    return render_template("index.html", page="check", models=RESULTS["models"], best=RESULTS["best"])


@app.get("/analysis")
def analysis():
    return render_template("analysis.html", page="analysis", eda=RESULTS["eda"])


@app.get("/comparison")
def comparison():
    return render_template("comparison.html", page="comparison", models=RESULTS["models"],
                           best=RESULTS["best"], test_size=RESULTS["test_size"], eda=RESULTS["eda"])


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    text = (data.get("message") or "").strip()
    chosen = data.get("model") if data.get("model") in MODELS else RESULTS["best"]
    if not text:
        return jsonify(error="Paste an email or message to check."), 400
    if len(text) > 20000:
        return jsonify(error="Message is too long (limit 20,000 characters)."), 400

    per_model = []
    for key, pipe in MODELS.items():
        p = float(pipe.predict_proba([text])[0][1])
        per_model.append({"key": key, "name": NAMES[key], "label": "spam" if p >= 0.5 else "ham",
                          "spam_probability": round(p * 100, 1)})
    main = next(m for m in per_model if m["key"] == chosen)
    return jsonify(main=main, all=per_model, signals=spam_signals(text) if main["label"] == "spam" else [])


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
