# Sentivo — Sentiment Intelligence App

A premium sentiment analysis web application built with **Streamlit**, powered by a **Logistic Regression + TF-IDF** model trained on Amazon product reviews. Paste any customer feedback or brand review and get instant positive/negative classification with confidence scoring.

---

## Features

- **Instant sentiment detection** — Positive or Negative classification
- **AI confidence score** — Probability of prediction shown as a percentage and progress bar
- **Glassmorphism UI** — Animated gradient background with frosted-glass card design
- **Text preprocessing** — HTML tag removal and punctuation cleaning before inference
- **Cached model loading** — Assets loaded once via `@st.cache_resource` for fast repeated use

---

## Project Structure

```
sentivo/
├── app.py                  # Streamlit web application
├── requirements.txt        # Python dependencies
├── sentiment_model.pkl     # Trained Logistic Regression model
├── tfidf_vectorizer.pkl    # Fitted TF-IDF vectorizer
└── label_encoder.pkl       # Fitted label encoder
```

---

## How It Works

### Training (Google Colab)

The model was trained in a Colab notebook on the [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) SQLite dataset:

1. **Data loading** — Reviews scored 3 (neutral) are excluded; scores < 3 → `negative`, scores > 3 → `positive`
2. **Deduplication** — Duplicate reviews (same user, time, and text) are removed
3. **Text cleaning** — HTML stripped, punctuation removed, lowercased, stopwords filtered, Snowball stemming applied
4. **Feature extraction** — TF-IDF with unigrams and bigrams (`ngram_range=(1,2)`)
5. **Model training** — Logistic Regression (`max_iter=1000`) with an 80/20 train/test split
6. **Export** — Model, vectorizer, and label encoder saved as `.pkl` files via `joblib`

### Inference (Streamlit App)

1. User pastes text into the input area
2. `clean_text()` strips HTML, removes punctuation, and lowercases the input
3. The TF-IDF vectorizer transforms the cleaned text
4. The Logistic Regression model predicts sentiment and outputs class probabilities
5. The label encoder converts the numeric prediction back to `positive` / `negative`
6. Results are displayed as color-coded tiles with a confidence progress bar

---

## Getting Started

### Prerequisites

- Python 3.8+
- The three `.pkl` files (pre-trained, included in the project folder)

### Installation

```bash
git clone <your-repo-url>
cd sentivo
pip install -r requirements.txt
```

### Running the App

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

> **Important:** `sentiment_model.pkl`, `tfidf_vectorizer.pkl`, and `label_encoder.pkl` must be in the same directory as `app.py`.

---

## Dependencies

| Package      | Purpose                                |
|--------------|----------------------------------------|
| streamlit    | Web application framework              |
| scikit-learn | TF-IDF vectorizer, Logistic Regression |
| joblib       | Model serialization / loading          |
| nltk         | Text preprocessing utilities           |

> Full pinned versions are listed in `requirements.txt`.

---

## Text Preprocessing

The `clean_text()` function in `app.py`:

```python
def clean_text(text):
    text = re.sub(r'<.*?>', ' ', text)                      # Strip HTML tags
    text = re.sub(r'[?|!|\'|"|#|.|,|)|(|\|/]', '', text)  # Remove punctuation
    return text.lower().strip()                              # Lowercase
```

> **Note:** Stemming is not applied at inference time (only during training). Unknown tokens are silently ignored by TF-IDF's `transform`, which may slightly affect edge-case predictions.

---

## UI Design

Custom CSS is injected via `st.markdown` to achieve:

- **Animated mesh gradient** background cycling through four colors (`#ee7752 → #e73c7e → #23a6d5 → #23d5ab`)
- **Glassmorphism card** with `backdrop-filter: blur(25px)` for a frosted-glass effect
- **Result tiles** color-coded green (positive) and red (negative)
- Streamlit's default header, footer, and menu hidden for a clean, app-like experience
