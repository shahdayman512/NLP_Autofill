#  NLP Autofill Project

**Solving the Autofill Problem using Natural Language Processing (NLP) Techniques**

---

##  Team Members

| # | Name          | ID       |
|---|---------------|----------|
| 1 | شهد ايمن خيري | 202320212 |
| 2 | شهد وليد على  | 202320251 |
| 3 |احمد ممدوح عبد النبى|202320086|
| 4 |احمد عبد الستار دياب |202320271|
| 5 |حسين اشرف الحسين|202320146|
| 6 |   يوسف محمد   |202320349|


---
##  Project Overview

An intelligent autofill system that uses **N-gram Language Modeling** (Bigram + Trigram)
to predict and suggest the next word(s) as the user types. Built on the
**Twitter Customer Support dataset** from Kaggle.

---

##  File Structure

```
nlp_autofill/
│
├── app.py            ← Streamlit UI (main entry point)
├── data_loader.py    ← Dataset loading & text cleaning
├── nlp_model.py      ← N-gram model (train, predict, save, load)
├── requirements.txt  ← Python dependencies
└── README.md         ← This file
```

---

##  Dataset

| Field | Value |
|-------|-------|
| Name | Customer Support on Twitter |
| Source | [Kaggle](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter) |
| File needed | `twcs.csv` |
| Size | ~2.8 million tweets |

**Download Steps:**
1. Go to the Kaggle link above
2. Download `twcs.csv`
3. Place it in the same folder as `app.py`

---

##  How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
streamlit run app.py
```

### 3. Open in browser
```
http://localhost:8501
```

>  If `twcs.csv` is not found, the app runs in **Demo Mode** using sample phrases.

---

##  How the Model Works

```
User types: "i need help"
         ↓
Step 1: Tokenise → ["i", "need", "help"]
         ↓
Step 2: Try Trigram  → look up ("need", "help") → {with: 42, from: 18, ...}
         ↓
Step 3: If empty, try Bigram → look up ("help") → {...}
         ↓
Step 4: If still empty → use most common unigrams
         ↓
Output: ["with", "my", "you", "the", "to", "please"]
```

### Module Breakdown

| Module | Responsibility |
|--------|----------------|
| `data_loader.py` | Load CSV, remove mentions/URLs/special chars, lowercase |
| `nlp_model.py` | Build frequency tables, predict next word, greedy auto-complete |
| `app.py` | Streamlit UI, sidebar settings, clickable suggestion pills, bar chart |

---

##  Features

-  **Word Suggestions** — Top-N next word predictions using Trigram → Bigram fallback
-  **Auto-Complete** — Extends the sentence greedily by N words
-  **Prediction Chart** — Bar chart showing frequency of suggested words
-  **Clickable Pills** — Click a suggestion to append it to your input
-  **Adjustable Settings** — Sidebar to control training size, suggestions count
-  **Model Caching** — Trained model saved to `model.pkl` to avoid retraining

---

*Built with Python · NLTK · Streamlit · Pandas*
