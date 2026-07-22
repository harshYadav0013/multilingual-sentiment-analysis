import streamlit as st
from predictor import predict_sentiment


# Page Configuration

st.set_page_config(
    page_title="Multilingual Sentiment Analysis",
    page_icon="🎯",
    layout="centered"
)

# Sidebar

with st.sidebar:

    st.title("📊 Model Information")

    st.markdown("---")

    st.write("### 🤖 Algorithm")
    st.success("Logistic Regression")

    st.write("### 🔤 Feature Extraction")
    st.success("TF-IDF")

    st.write("### 📂 Dataset")
    st.info("18,527 Product Reviews")

    st.write("### 🎯 Supported Classes")

    st.write("🟢 Positive")
    st.write("🟡 Neutral")
    st.write("🔴 Negative")

    st.markdown("---")

    st.caption("Developed by Harsh Yadav")


# Main Title

st.title("🎯 Multilingual Sentiment Analysis")

st.caption(
    "Predict customer sentiment using Machine Learning and Natural Language Processing."
)

st.divider()


# User Input

review = st.text_area(
    "Enter Review",
    placeholder="Example: This phone is amazing. Camera quality is awesome.",
    height=180
)

analyze = st.button(
    "🔍 Analyze Review",
    use_container_width=True
)


# Prediction

if analyze:

    if review.strip() == "":
        st.warning("⚠ Please enter a review before analyzing.")

    else:

        with st.spinner("Analyzing review..."):

            processed, prediction, confidence = predict_sentiment(review)

        st.divider()

        st.subheader("📊 Prediction Result")

        col1, col2 = st.columns(2)

  
        # Prediction
       
        with col1:

            if prediction.lower() == "positive":

                st.success("😊 Positive Review")

            elif prediction.lower() == "negative":

                st.error("😞 Negative Review")

            else:

                st.warning("😐 Neutral Review")

        # Confidence
      
        with col2:

            st.metric(
                label="Confidence",
                value=f"{confidence:.2f}%"
            )

        st.write(f"**Model Confidence : {confidence:.2f}%**")

        st.progress(confidence / 100)

        st.divider()

     
        # Original Review
      
        st.subheader("📝 Original Review")

        st.text_area(
            "",
            value=review,
            disabled=True,
            height=120
        )

        # Processed Review
      
        st.subheader("🧹 Processed Review")

        st.text_area(
            "",
            value=processed,
            disabled=True,
            height=100
        )

# About Project

st.divider()

with st.expander("ℹ️ About this Project"):

    st.markdown(
        """
### 🎯 Project Overview

This application predicts the sentiment of product reviews using **Natural Language Processing (NLP)** and **Machine Learning**.

### ⚙️ Machine Learning Pipeline

- Text Cleaning
- Tokenization
- Stopword Removal
- Lemmatization
- TF-IDF Vectorization
- Logistic Regression Classification

### 📈 Supported Sentiments

- 🟢 Positive
- 🟡 Neutral
- 🔴 Negative

### 🛠 Tech Stack

- Python
- Pandas
- NLTK
- Scikit-Learn
- Streamlit
        """
    )

# Footer

st.divider()

st.caption(
    "Built with ❤️ using Python • Scikit-Learn • TF-IDF • Logistic Regression • Streamlit"
)