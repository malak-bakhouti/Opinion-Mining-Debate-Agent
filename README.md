# Opinion Mining & Debate-Preparation Agent 💬

**Who is for, against or neutral on climate change?** This project detects the stance of tweets toward the claim *"Climate Change is a Real Concern"*, compares four families of NLP methods (TF-IDF, Word2Vec, a frozen Transformer and a small LLM), then reuses them in an interactive agent that analyses a debate motion and generates presentation slides.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/malak-bakhouti/Opinion-Mining-Debate-Preparation-Agent/blob/main/opinion_mining_debate_agent.ipynb)
![Python](https://img.shields.io/badge/Python-3-blue)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

## Academic context

| | |
|---|---|
| **Program** | Master MIAGE IA2 – Applied Artificial Intelligence, Université Côte d'Azur (double degree delivered at EMSI Rabat) |
| **Module** | Traitement naturel du langage (Natural Language Processing) |
| **Professor** | Cyprien Michel-Deletie |
| **Period** | December 2026 |
| **Authors** | [Malak Bakhouti](https://github.com/malak-bakhouti) & Youssra Akaili |

**Highlights**
- Best model: frozen **DistilRoBERTa** embeddings + logistic regression, **macro F1 = 0.571** on the official test set.
- Human-in-the-loop agent: a small LLM (**Qwen2.5-0.5B**) routes free-text requests, while Python executes every action, validates the slides and logs each decision.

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

## Limitations

- **Very small and imbalanced dataset**: 355 training tweets, only 13 labelled `against`. Even the best model finds only 2 of the 11 `against` tweets in the test set (recall 0.18).
- **Small validation set** (40 tweets, 2 `against`): choices made on validation are fragile. Two variants of the best model tie on validation; the `balanced` one was kept because it addresses the class imbalance.
- **Topic is not stance**: models tend to label any climate-related vocabulary as `favor`, and sarcasm is often missed.
- **Small LLM (0.5B parameters)**: it confuses negative tone with `against`, and its bullet-point rewrites can distort the original opinion. The slides carry a warning about this.
- **Intent router**: 9/12 correct on unseen requests. Unrecognised requests fall back to code 0 and the agent asks again; every routing decision is logged.

## Future work

- Fine-tune the Transformer instead of freezing it, or use data augmentation for the `against` class.
- Try a larger instruction-tuned LLM for zero-shot stance detection and for the intent router.
- Extract the agent parameters (space, backend, k) directly from the user's request (slot filling).

---

## How to run

The notebook was developed on **Google Colab with a T4 GPU**.

```bash
pip install -r requirements.txt
jupyter notebook opinion_mining_debate_agent.ipynb
```

- Random seed fixed to **42** everywhere for reproducibility.
- Tested on Google Colab (December 2026) with torch 2.14.1 and numpy 2.4.6.
- Notebook comments and explanations are written in French.
- Earlier attempts (prompts, cleaning checks, first versions of some functions) are kept on purpose, as required by the assignment, to show the reasoning.
- Models are downloaded from the Hugging Face Hub on first run (`distilroberta-base`, `Qwen/Qwen2.5-0.5B-Instruct`).
- The slide renderer module `slide_renderer.py` is provided by the course and is written by a cell of the notebook.

## Repository structure

```
├── opinion_mining_debate_agent.ipynb   # full notebook, executed, with outputs
├── images/                             # figures, agent diagram and generated slides
├── requirements.txt
├── LICENSE
└── README.md
```

## License

MIT — see [LICENSE](LICENSE).

## Tech stack

Python · scikit-learn · gensim · PyTorch · Hugging Face Transformers & Datasets · Qwen2.5-0.5B-Instruct · pandas · matplotlib · Pillow
