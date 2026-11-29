# 🍔 Amazon Food Reviews — Sentiment Classification (End-to-End ML Project)

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange.svg)](https://scikit-learn.org/)
[![NLTK](https://img.shields.io/badge/NLTK-3.x-green.svg)](https://www.nltk.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end NLP pipeline that classifies **~568,000 Amazon Fine Food Reviews** as **Positive**, **Neutral**, or **Negative** using traditional machine learning models. The best model (**Linear SVM**) achieves **~89% accuracy** and **0.76 macro F1-score**.

---

## 📋 Table of Contents

- [Problem Statement](#-problem-statement)
- [Business Objective](#-business-objective)
- [Project Pipeline](#-project-pipeline)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Installation & Setup](#-installation--setup)
- [Results](#-results)
- [Key Findings](#-key-findings)
- [Technologies Used](#-technologies-used)
- [Future Improvements](#-future-improvements)

---

## 🎯 Problem Statement

Build an NLP model that predicts whether an Amazon Food Review is **Positive**, **Neutral**, or **Negative** based on the customer's review text.

---

## 💼 Business Objective

- **Understand customer opinions at scale** (~500,000+ reviews)
- **Automatically classify reviews** as positive / neutral / negative
- **Identify product issues** from negative feedback clusters
- **Reduce manual review reading** and support data-driven business decisions

---

## 🔄 Project Pipeline

```
1. Load & Inspect Data
        │
        ▼
2. Clean Data (drop unused columns, handle labels)
        │
        ▼
3. Exploratory Data Analysis (EDA)
        │
        ▼
4. Text Pre-processing (cleaning review text)
        │
        ▼
5. Feature Engineering (TF-IDF Vectorization)
        │
        ▼
6. Train / Test Split (80/20)
        │
        ▼
7. Train Multiple ML Models
        │
        ▼
8. Evaluate & Compare Models
        │
        ▼
9. Bonus: Rule-based Sentiment Check (VADER)
        │
        ▼
10. Save Final Model
```

---

## 📊 Dataset

- **Source:** [Amazon Fine Food Reviews (Kaggle)](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)
- **Records:** 568,454 reviews
- **Columns used:** `Score` (1–5 star rating) and `Text` (review body)
- **Label mapping:**
  | Star Rating | Sentiment Label |
  |:-----------:|:---------------:|
  | 1–2         | Negative        |
  | 3           | Neutral         |
  | 4–5         | Positive        |

> **Note:** The dataset CSV is **not** included in this repository (exceeds GitHub's 100MB file size limit). Download it from Kaggle and place it in the `Dataset/` folder as `AmazonFoodReviews.csv`.

### Sentiment Distribution

The dataset is **heavily imbalanced** — the majority of reviews are positive:

<p align="center">
  <img src="Results/Sentiment Dist.png" alt="Sentiment Distribution" width="500"/>
</p>

| Sentiment | Count    | Percentage |
|-----------|----------|------------|
| Positive  | ~443,000 | ~78%       |
| Negative  | ~82,000  | ~14%       |
| Neutral   | ~43,000  | ~8%        |

---

## 📁 Project Structure

```
Amazon_Food_Review/
│
├── Dataset/
│   └── AmazonFoodReviews.csv          # Raw dataset (not tracked by git)
│
├── Jupyter Notebook/
│   └── AmazonFoodReviews_EndToEnd.ipynb  # Complete end-to-end notebook
│
├── Models/
│   ├── best_sentiment_model.pkl        # Saved best model (Linear SVM)
│   └── tfidf_vectorizer.pkl            # Saved TF-IDF vectorizer
│
├── Results/
│   ├── Confusion_matrix.png            # Confusion matrix for best model
│   ├── Model_comparison.png            # Bar chart comparing all models
│   └── Sentiment Dist.png              # Sentiment distribution chart
│
├── .gitignore
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/SatyajeetGawali04/Amazon_Food_Review_Project.git
cd Amazon_Food_Review_Project
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk joblib
```

### 4. Download the Dataset

Download the [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) dataset from Kaggle and place `Reviews.csv` (renamed to `AmazonFoodReviews.csv`) inside the `Dataset/` folder.

### 5. Run the Notebook

```bash
jupyter notebook "Jupyter Notebook/AmazonFoodReviews_EndToEnd.ipynb"
```

---

## 📈 Results

### Model Comparison

Four models were trained and evaluated using **macro-averaged** metrics (so every class counts equally regardless of size):

| Model               | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) |
|---------------------|:--------:|:-----------------:|:--------------:|:----------:|
| **Linear SVM** ⭐    | **0.891** | **0.746**         | **0.774**      | **0.759**  |
| Logistic Regression | 0.852    | 0.692             | 0.794          | 0.726      |
| Random Forest       | 0.786    | 0.615             | 0.703          | 0.640      |
| Naive Bayes         | 0.855    | 0.793             | 0.540          | 0.582      |

<p align="center">
  <img src="Results/Model_comparison.png" alt="Model Comparison" width="650"/>
</p>

### Best Model: Linear SVM — Confusion Matrix

<p align="center">
  <img src="Results/Confusion_matrix.png" alt="Confusion Matrix — Linear SVM" width="500"/>
</p>

| Actual \ Predicted | Pred Negative | Pred Neutral | Pred Positive |
|--------------------|:------------:|:------------:|:-------------:|
| **Actual Negative** | **13,234**   | 1,563        | 1,610         |
| **Actual Neutral**  | 1,546        | **4,933**    | 2,049         |
| **Actual Positive** | 2,423        | 3,152        | **83,181**    |

---

## 🔑 Key Findings

1. **Linear SVM is the best model** — highest accuracy (89.1%) and macro F1-score (0.759) among all tested models.
2. **Class imbalance is a challenge** — the Neutral class (~8% of data) is hardest to predict. Using `class_weight='balanced'` helped but didn't fully resolve this.
3. **TF-IDF works well** as a feature extraction method for traditional ML models on this dataset.
4. **Text pre-processing matters** — lowercasing, removing punctuation/HTML/special characters, and stopword removal all contribute to cleaner features.
5. **VADER (rule-based sentiment)** provides a useful baseline but is outperformed by trained ML models.

---

## 🛠️ Technologies Used

| Category             | Tools / Libraries                                              |
|----------------------|----------------------------------------------------------------|
| **Language**         | Python 3.8+                                                   |
| **Data Handling**    | Pandas, NumPy                                                 |
| **Visualization**    | Matplotlib, Seaborn                                           |
| **NLP / Text**       | NLTK (stopwords, VADER), regex, string                        |
| **Feature Eng.**     | TF-IDF Vectorizer (scikit-learn)                               |
| **ML Models**        | Logistic Regression, Multinomial Naive Bayes, Linear SVM, Random Forest |
| **Evaluation**       | Accuracy, Precision, Recall, F1-score, Confusion Matrix       |
| **Model Persistence**| Joblib                                                        |

---

## 🚀 Future Improvements

- [ ] Experiment with **deep learning** models (LSTM, BERT) for better Neutral class detection
- [ ] Apply **oversampling / SMOTE** to address class imbalance
- [ ] Add **word embeddings** (Word2Vec, GloVe) as an alternative to TF-IDF
- [ ] Build a **Streamlit / Flask web app** for real-time review sentiment prediction
- [ ] Perform **hyperparameter tuning** (GridSearchCV / RandomizedSearchCV)
- [ ] Include **cross-validation** for more robust evaluation
- [ ] Add **error analysis** to understand misclassification patterns

---

## 📄 License

This project is for educational and portfolio purposes.

---

## 👤 Author

**Satyajeet Gawali**
- GitHub: [@SatyajeetGawali04](https://github.com/SatyajeetGawali04)
