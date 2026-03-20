import streamlit as st
import joblib
import numpy as np

model = joblib.load("titanic.pkl")

st.title("Titanic Survival Prediction App")

st.write("Enter passenger details")

pclass = st.selectbox("Passenger Class",[1,2,3])
sex = st.selectbox("Sex",["male","female"])
age = st.slider("Age",0,80,25)
sibsp = st.slider("Siblings/Spouse",0,5,0)
parch = st.slider("Parents/Children",0,5,0)
fare = st.slider("Fare",0,500,50)
embarked = st.selectbox("Embarked",['S','C','Q'])

sex = 0 if sex=="male" else 1

if st.button("Predict Survival"):

    features = np.array([[pclass,sex,age,sibsp,parch,fare,embarked]])

    probability = model.predict_proba(features)

    survival_prob = probability[0][1]   # probability of Survived

    st.write("Survival Probability:", round(survival_prob,2))

    if survival_prob >= 0.8:
        st.success("Passenger Likely Survived")
    else:
        st.error("Passenger Likely Did Not Survive")