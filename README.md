# 🎯 Multilingual Sentiment Analysis

An end-to-end Machine Learning and Natural Language Processing (NLP) project that predicts the sentiment of multilingual product reviews.

The application classifies reviews into:

- 🟢 Positive
- 🟡 Neutral
- 🔴 Negative

The project includes a complete preprocessing pipeline, model training, evaluation, and deployment using Streamlit.

---

# 🚀 Features

### Single Review Analysis

- Predict sentiment of a single review
- Confidence score
- Displays processed review
- Interactive Streamlit interface

### Batch CSV Analysis

- Upload CSV files
- Predict sentiment for every review
- Download processed CSV
- Bar chart visualization
- Pie chart visualization
- Sentiment distribution statistics

---

# 🛠 Tech Stack

- Python
- Pandas
- NumPy
- NLTK
- Scikit-Learn
- Streamlit
- Joblib
- Matplotlib

---

# 📚 Machine Learning Pipeline

1. Data Collection
2. Exploratory Data Analysis (EDA)
3. Text Cleaning
4. Tokenization
5. Stopword Removal
6. Lemmatization
7. Bag of Words
8. TF-IDF Vectorization
9. Model Training
10. Hyperparameter Tuning (GridSearchCV)
11. Model Evaluation
12. Deployment using Streamlit

---

# 🤖 Models Evaluated

- Logistic Regression ✅ (Selected)
- Multinomial Naive Bayes
- Linear Support Vector Machine (Linear SVM)

Logistic Regression achieved the best overall performance and was selected for deployment.

---

# 📂 Project Structure

```text
multilingual-sentiment-analysis
│
├── app
│   ├── app.py
│   ├── predictor.py
│   ├── preprocessing.py
│   └── pages
│       └── CSV_Analyzer.py
│
├── models
│   ├── sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── notebooks
├── data
├── reports
├── scripts
├── requirements.txt
└── README.md
```

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/multilingual-sentiment-analysis.git
```

Go to project folder

```bash
cd multilingual-sentiment-analysis
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app/app.py
```

---

# 📈 Future Improvements

- Deep Learning (LSTM)
- Transformer Models (BERT)
- Better UI Design
- Docker Deployment
- Cloud Deployment
- Multi-language Translation Support

---

# 👨‍💻 Author

**Harsh Yadav**

MCA Student | Java Backend Developer | Machine Learning Enthusiast