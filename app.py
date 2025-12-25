import streamlit as st
import pickle
import numpy as np

# Load trained model
model = pickle.load(open("model/iris_model.pkl", "rb"))

st.title("🌸 Iris Flower Multi-Class Prediction")

st.write("This model predicts **3 flower species**")

# User inputs
sl = st.number_input("Sepal Length", 0.0)
sw = st.number_input("Sepal Width", 0.0)
pl = st.number_input("Petal Length", 0.0)
pw = st.number_input("Petal Width", 0.0)

if st.button("Predict Species"):
    input_data = np.array([[sl, sw, pl, pw]])
    prediction = model.predict(input_data)
    probabilities = model.predict_proba(input_data)

    st.success(f"🌼 Predicted Class: {prediction[0]}")

    st.subheader("Class Probabilities")
    st.write({
        "Setosa": probabilities[0][0],
        "Versicolor": probabilities[0][1],
        "Virginica": probabilities[0][2]
    })
