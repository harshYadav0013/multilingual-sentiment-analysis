import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from predictor import predict_dataframe

st.set_page_config(
    page_title="CSV Sentiment Analyzer",
    page_icon="📂",
    layout="wide"
)

st.title("📂 Batch Sentiment Analysis")

st.caption(
    "Upload a CSV file and predict sentiment for every review using the trained Machine Learning model."
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    st.divider()

    review_column = st.selectbox(
        "Select the Review Column",
        df.columns
    )

    if st.button(
        "🚀 Predict Sentiments",
        use_container_width=True
    ):

        with st.spinner("Analyzing Reviews..."):

            result = predict_dataframe(df, review_column)

        st.success("Prediction Completed Successfully!")

        st.divider()

        st.subheader("Prediction Preview")

        st.dataframe(result.head(10))

        st.divider()

        st.subheader("📊 Sentiment Distribution")

        counts = result["predicted_sentiment"].value_counts()

        col1, col2 = st.columns(2)

        with col1:

            st.metric("Total Reviews", len(result))
            st.metric("Positive", counts.get("positive", 0))
            st.metric("Neutral", counts.get("neutral", 0))
            st.metric("Negative", counts.get("negative", 0))

        with col2:

            st.bar_chart(counts)

        st.divider()

        st.subheader("🥧 Pie Chart")

        fig, ax = plt.subplots(figsize=(6,6))

        ax.pie(
            counts,
            labels=counts.index,
            autopct="%1.1f%%",
            startangle=90
        )

        ax.axis("equal")

        st.pyplot(fig)

        st.divider()

        csv = result.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 Download Predicted CSV",
            data=csv,
            file_name="predicted_reviews.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.divider()

        with st.expander("View Complete Dataset"):

            st.dataframe(result)