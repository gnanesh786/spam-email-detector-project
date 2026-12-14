# Spam Email Classifier Comparison

Flask website + 3 classifiers (Logistic Regression, SVM, XGBoost) on the SMS Spam Collection.

Pages: **Check a message** · **Dataset analysis** (spam ratio, common words, message length) · **Model comparison** (accuracy, precision, recall, F1).
The written report is in `REPORT.md`.

## Run it (VS Code terminal)
```
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python train_model.py            # trains models, saves results to model/
python app.py                    # open http://127.0.0.1:5000
```
The SMS Spam Collection is already in `data/spam.tsv`. To use the Kaggle `spam.csv` instead, drop it in `data/` (it takes priority), then re-run `train_model.py`.
