# Opinion Mining & Debate-Preparation Agent

Stance classification of climate tweets, from classical machine learning to small LLMs, and an interactive LLM agent that prepares debate slides.

Graded NLP project — Master MIAGE IA2 (Applied AI), Université Côte d'Azur, delivered at EMSI Rabat · 2026
Authors: **Youssra Akaili** & **Malak Bakhouti**

---

## Task

- **Dataset:** [`cardiffnlp/tweet_eval`](https://huggingface.co/datasets/cardiffnlp/tweet_eval), configuration `stance_climate` (SemEval 2016, Task 6)
- **Target:** "Climate Change is a Real Concern"
- **Classes:** `none` (0), `against` (1), `favor` (2)
- **Splits:** 355 train · 40 validation · 169 test

The main difficulty is a strong class imbalance: only **13 `against` tweets** (3.7 %) in the training set. Macro F1 is therefore used as the main metric.

![Class distribution](images/class_distribution.png)

---

## Part 1 — Comparing classification methods

| Step | Method |
|---|---|
| 1 | Exploration and light regex cleaning (`#SemST`, `@user` removed, hashtag words kept) |
| 2 | TF-IDF + Logistic Regression / LinearSVC / Multinomial Naive Bayes |
| 3a | Word2Vec (gensim, trained on the train split) + Logistic Regression |
| 3b | Frozen Transformer (`distilroberta-base`, mean pooling) + Logistic Regression |
| 4 | Small LLM `Qwen/Qwen2.5-0.5B-Instruct`, zero-shot and few-shot |
| 5 | Comparative evaluation on the same test split, confusion matrices, error analysis |

### Results (test set, 169 tweets)

| Method | Accuracy | Macro F1 |
|---|---|---|
| **DistilRoBERTa (frozen) + scaler + LogReg (balanced)** | **0.769** | **0.571** |
| DistilRoBERTa (frozen) + LogReg | 0.775 | 0.490 |
| TF-IDF + LinearSVC (balanced) | 0.710 | 0.414 |
| TF-IDF + LogReg | 0.728 | 0.401 |
| Word2Vec + scaler + LogReg | 0.621 | 0.366 |
| Qwen2.5-0.5B few-shot (1 example per class) | 0.367 | 0.346 |
| Qwen2.5-0.5B zero-shot | 0.331 | 0.324 |
| Baseline (majority class) | 0.728 | 0.281 |

![F1 comparison](images/f1_comparison.png)

**Key findings**
- Accuracy is misleading here: always predicting `favor` already reaches 0.728.
- The frozen Transformer performs best thanks to large-scale pre-training, which compensates for the very small dataset.
- Word2Vec trained on ~6,000 words learns no useful semantics.
- The 0.5B LLM receives the target in its prompt but confuses negative tone with `against` and over-predicts that class.

![Confusion matrices](images/confusion_matrices.png)

---

## Part 2 — Interactive debate-preparation agent

A Human-in-the-Loop agent that runs in the terminal (`input()`):

1. The user enters a **motion** (e.g. "Is climate change a hoax?") and chooses whether label meaning should be inverted relative to the dataset target.
2. **Tool 1 – `retrieve_texts`** finds the k most similar tweets (cosine similarity, TF-IDF or recentred frozen-Transformer space).
3. **Tool 2 – `analyze_opinions`** classifies them with a Part 1 backend and reports the backend's test F1.
4. At each turn, an **LLM intent router** maps the free-text request to an action code (0–4), and a **deterministic Python state machine** executes it: change parameters, draft slides, export PNG slides, show the log and quit.
5. **Tool 3 – `Generer_Images_Slides`** (course-provided renderer) produces 3 PNG slides; slides are validated before rendering.

Design principle: **the LLM understands, Python acts.** The LLM only classifies the request and rewrites bullet points; all execution, state updates and format constraints are handled by Python. Every decision is recorded in a session log.

![Agent architecture](images/agent_architecture.png)

### Generated slides (example session)

| | | |
|---|---|---|
| ![Slide 1](images/slides/slide_01.png) | ![Slide 2](images/slides/slide_02.png) | ![Slide 3](images/slides/slide_03.png) |

---

## How to run

The notebook was developed on **Google Colab with a T4 GPU**.

```bash
pip install -r requirements.txt
jupyter notebook opinion_mining_debate_agent.ipynb
```

- Random seed fixed to **42** everywhere for reproducibility.
- Models are downloaded from the Hugging Face Hub on first run (`distilroberta-base`, `Qwen/Qwen2.5-0.5B-Instruct`).
- The slide renderer module `slide_renderer.py` is provided by the course and is written by a cell of the notebook.

## Repository structure

```
├── opinion_mining_debate_agent.ipynb   # full notebook, executed, with outputs
├── images/                             # figures, agent diagram and generated slides
├── requirements.txt
└── README.md
```

## Tech stack

Python · scikit-learn · gensim · PyTorch · Hugging Face Transformers & Datasets · Qwen2.5-0.5B-Instruct · pandas · matplotlib · Pillow
