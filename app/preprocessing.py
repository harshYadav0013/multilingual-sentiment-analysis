## imports
import re

import nltk

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("punkt_tab", quiet=True)

##  creat objects
lemmatizer = WordNetLemmatizer()

english_stopwords = set(stopwords.words("english"))

english_stopwords.discard("not")
english_stopwords.discard("no")
english_stopwords.discard("never")

## basic cleaning
def basic_clean(text):

    text = text.lower()

    text = re.sub(r"http\S+|www\S+", "", text)

    text = re.sub(r"@\w+", "", text)

    text = re.sub(r"#", "", text)

    text = re.sub(r"\d+", "", text)

    text = re.sub(r"[^a-zA-Z\s]", "", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text

## tokenize
def tokenize(text):

    return word_tokenize(text)

## remove the stopwords
def remove_stopwords(tokens):

    filtered = []

    for word in tokens:

        if word not in english_stopwords:

            filtered.append(word)

    return filtered

## lematize

def lemmatize(tokens):

    lemmas = []

    for word in tokens:

        lemma = lemmatizer.lemmatize(word, pos="v")

        lemmas.append(lemma)

    return lemmas

## join tokens
def join_tokens(tokens):

    return " ".join(tokens)
    
## join them
def preprocess_text(review):

    review = basic_clean(review)

    tokens = tokenize(review)

    tokens = remove_stopwords(tokens)

    tokens = lemmatize(tokens)

    review = join_tokens(tokens)

    return review


