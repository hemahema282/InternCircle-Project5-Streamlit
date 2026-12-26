import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")

FEATURES = ["pclass", "sex", "age", "fare"]

@st.cache_resource
def load_model():
    df = sns.load_dataset("titanic")
    df = df[FEATURES + ["survived"]].dropna()
    df["sex"] = df["sex"].map({"female": 1, "male": 0})
    X = df[FEATURES]
    y = df["survived"]
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model

st.title("🚢 Titanic Survival Prediction App")
st.write("Adjust passenger details below to estimate survival probability.")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3], help="1 = First, 2 = Second, 3 = Third")
    sex = st.radio("Gender", ["Female", "Male"], horizontal=True)

with col2:
    age = st.slider("Age (Years)", min_value=1, max_value=80, value=28)
    fare = st.slider("Ticket Fare ($)", min_value=0, max_value=500, value=32)

if st.button("Predict Survival", type="primary"):
    try:
        model = load_model()
        sex_encoded = 1 if sex == "Female" else 0
        input_data = pd.DataFrame([[pclass, sex_encoded, age, fare]], columns=FEATURES)
        
        probability = model.predict_proba(input_data)[0][1]
        
        st.subheader("Prediction Result")
        st.metric(label="Survival Probability", value=f"{probability:.1%}")
        
        if probability >= 0.5:
            st.success("High chance of survival based on historical patterns.")
        else:
            st.warning("Low chance of survival based on historical patterns.")
            
        st.caption("Educational model trained on the Titanic dataset. Not real-world advice.")
        
    except Exception as e:
        st.error(f"Error: {e}")
