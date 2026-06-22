import streamlit as st
import joblib
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="Movie Review Sentiment Analysis",
    page_icon="🎬",
    layout="wide"
)

# Load files
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
df = pd.read_csv("IMDB Dataset.csv")

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Prediction", "Analytics", "About"])

# HOME
if page == "Home":
    st.title("🎬 Movie Review Sentiment Analysis")
    st.subheader("Horizon Intern | Machine Learning Domain")

    c1, c2, c3 = st.columns(3)
    c1.metric("Dataset Samples", "50,000")
    c2.metric("Classes", "2")
    c3.metric("Accuracy", "89%")

    st.info("""
    This project predicts whether a movie review is Positive or Negative.
    """)

# PREDICTION
elif page == "Prediction":
    st.title("Prediction Dashboard")

    review = st.text_area("Enter Movie Review")

    if st.button("Predict Sentiment"):
        vec = vectorizer.transform([review])
        prediction = model.predict(vec)
        prob = model.predict_proba(vec)

        confidence = max(prob[0]) * 100

        if prediction[0] == 1:
            st.success("Positive Review 😊")
        else:
            st.error("Negative Review 😞")

        st.metric("Confidence", f"{confidence:.2f}%")

# ANALYTICS
elif page == "Analytics":
    st.title("Analytics Dashboard")

    sentiment_counts = df['sentiment'].value_counts()

    fig = px.pie(
        values=sentiment_counts.values,
        names=sentiment_counts.index,
        title="Sentiment Distribution"
    )
    st.plotly_chart(fig)

# ABOUT
elif page == "About":
    st.title("About Project")

    st.write("""
    Internship Name: Horizon Intern  
    Domain: Machine Learning  
    Project Name: Sentiment Analysis on Movie Reviews  
    Model Used: Logistic Regression  
    """)

    st.write("Developed by Pratiksha Pawar")