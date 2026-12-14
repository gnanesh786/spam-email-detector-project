# Spam Email Classifier Comparison — Short Report

**Data:** SMS Spam Collection (UCI), 5,574 messages. After removing 403 exact duplicates: **5,169 messages**.
**Method:** TF-IDF features (English stop words removed), 80/20 stratified split (4,135 train / 1,034 test), three classifiers: Logistic Regression, linear Support Vector Machine (probability-calibrated), XGBoost (100 trees, depth 10).

## 1. What the data looks like

| | Spam | Ham (legitimate) |
|---|---|---|
| Messages | 653 (12.6%) | 4,516 (87.4%) |
| Average length | 137.7 characters / 23.7 words | 70.9 characters / 14.2 words |
| Median length | 148 characters | 53 characters |

- **Imbalanced classes:** only about 1 in 8 messages is spam. A model that always answered "ham" would be 87.4% accurate, so accuracy alone is a weak yardstick and precision/recall are needed.
- **Length is a signal:** spam is typically twice as long as normal messages and rarely very short (the longest spam is 223 characters; legitimate messages vary from a few words to 910 characters).
- **Common words:** spam is dominated by sales and action words — *free, txt, stop, mobile, text, reply, claim, www, prize*. Ham uses everyday conversational words — *just, ok, got, know, like, good, come*.

## 2. Results (1,034 test messages, 131 of them spam)

| Model | Accuracy | Precision | Recall | F1 | Spam missed | Good mail wrongly flagged |
|---|---|---|---|---|---|---|
| Logistic Regression | 95.65% | **97.78%** | 67.18% | 79.64% | 43 | **2** |
| **Support Vector Machine** | **97.97%** | 93.65% | **90.08%** | **91.83%** | **13** | 8 |
| XGBoost | 97.00% | 97.17% | 78.63% | 86.92% | 28 | 3 |

Training time was under 3 seconds for every model, and prediction takes a fraction of a millisecond per message, so speed does not separate them (exact times depend on the computer).

## 3. Which model works best, and why

**The Support Vector Machine is the best overall**, with the highest accuracy (97.97%), recall (90.08%) and F1 (91.83%). It catches 118 of 131 spam messages, against 88 for Logistic Regression and 103 for XGBoost.

**Why SVM does well here:** TF-IDF turns each message into a very high-dimensional, sparse vector in which spam and ham are close to linearly separable. A linear SVM looks for the widest margin between the classes, which suits that setting, and its calibrated scores use a threshold that finds more of the minority (spam) class.

**Why the others fall short:**
- *Logistic Regression* is very precise (only 2 good messages flagged) but cautious: with spam being only 12.6% of the data, it leaves many spam messages below the 50% threshold and misses a third of them. Its recall could be improved by class weighting or a lower decision threshold.
- *XGBoost* sits in between. Tree models are not a natural fit for sparse word-weight vectors, where a few strong keywords matter most, and it needs more tuning to catch up.

**Trade-off:** the SVM's gain in recall costs some precision (8 good messages wrongly flagged versus 2–3). If wrongly blocking real mail is considered worse than letting some spam through, Logistic Regression or XGBoost would be the safer choice. For a typical filter that balances both, SVM is the best pick.

## 4. Limitations
- One random 80/20 split; with only 131 spam messages in the test set, a difference of a few messages moves the percentages noticeably. Cross-validation would give more reliable estimates.
- Models were run with near-default settings; hyperparameter tuning could change the ranking.
- The dataset is English-language SMS from the mid-2000s; modern email spam is longer and differs in style.
