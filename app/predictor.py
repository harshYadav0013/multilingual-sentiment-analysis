## imports
import joblib
import os

from preprocessing import preprocess_text

## load the files of model and vectoried 
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "sentiment_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

## funtion for prediction
def predict_sentiment(review):

    processed_review = preprocess_text(review)

    vector = vectorizer.transform([processed_review])

    prediction = model.predict(vector)[0]

    probability = model.predict_proba(vector).max()* 100

    return processed_review, prediction, probability

##
if __name__ == "__main__":

    review = "This phone is amazing. Camera quality is awesome."

    processed, prediction, confidence = predict_sentiment(review)

    print("Processed :", processed)
    print("Prediction :", prediction)
    print(f"Confidence : {confidence:.2f}%")



def predict_dataframe(df, review_column):

    df = df.copy()

    processed_reviews = []

    predictions = []

    confidences = []

    for review in df[review_column]:

        processed, prediction, confidence = predict_sentiment(str(review))

        processed_reviews.append(processed)
        predictions.append(prediction)
        confidences.append(round(confidence, 2))

    df["processed_review"] = processed_reviews
    df["predicted_sentiment"] = predictions
    df["confidence"] = confidences

    return df