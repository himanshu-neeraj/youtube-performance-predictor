import joblib
import pandas as pd
import streamlit as st
from features import make_features, FEATURES

st.set_page_config(page_title="YouTube Performance Predictor", page_icon="📊")  # browser tab title

@st.cache_resource  # load the model only once
def load_model():
    return joblib.load("model.joblib")

saved = load_model()  # pipeline, cut-offs and tips
TIERS = ["Low", "Medium", "High (Viral)"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

st.title("YouTube Performance Predictor")
st.write("Plan a video and see which view tier it resembles among past trending videos in India.")

title = st.text_input("Video title")  # input fields
tags = st.text_input("Tags, separated by commas")
category = st.selectbox("Category", saved["categories"])
description = st.text_area("Description")
left, right = st.columns(2)
day = left.selectbox("Upload day", DAYS)
hour = right.slider("Upload hour (IST)", 0, 23, 18)

if st.button("Predict performance", type="primary"):  # runs when clicked
    if not title.strip():
        st.error("Enter a video title first.")
    else:
        row = pd.DataFrame([{  # inputs as one row
            "title": title,
            "tags": "|".join(t.strip() for t in tags.split(",") if t.strip()),
            "description": description,
            "category_name": category,
            "publish_day": day,
            "publish_hour": hour,
        }])
        model = saved["pipeline"]
        X = make_features(row)[FEATURES]  # same features as training
        probs = model.predict_proba(X)[0]  # probability per tier
        st.subheader(f"Predicted tier: {TIERS[int(probs.argmax())]}")
        for name, p in zip(TIERS, probs):
            st.progress(float(p), text=f"{name}: {p:.0%}")
        low, high = saved["cuts"]
        st.caption(f"Low: up to {low:,.0f} views. High: above {high:,.0f} views.")

        tip = saved["tips"].get(category)  # patterns from training data
        if tip:
            st.subheader("What High-tier videos in this category looked like")
            st.write(f"Most common upload hour: {tip['hour']}:00 IST")
            st.write(f"Most common upload day: {tip['day']}")
            st.write(f"Typical title length: {tip['title_length']} characters")
            st.write(f"Typical number of tags: {tip['tag_count']}")
            st.caption("These are patterns in past data. Changing them does not guarantee more views.")
