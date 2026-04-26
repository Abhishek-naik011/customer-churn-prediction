import streamlit as st
import pickle
import numpy as np

# ------------------ TITLE ------------------
st.set_page_config(page_title="Churn Prediction App")
st.title("Customer Churn Prediction")

# ------------------ LOAD MODEL SAFELY ------------------
@st.cache_resource
def load_model():
    try:
        with open("model.pkl", "rb") as file:
            model = pickle.load(file)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_model()

# ------------------ CHECK MODEL ------------------
if model is None:
    st.stop()

# ------------------ INPUTS ------------------
st.subheader("Enter Input Values")

feature1 = st.number_input("Feature 1", value=0.0)
feature2 = st.number_input("Feature 2", value=0.0)

# ------------------ PREDICTION ------------------
if st.button("Predict"):
    try:
        input_data = np.array([[feature1, feature2]])
        prediction = model.predict(input_data)

        st.success(f"Prediction: {prediction[0]}")
    except Exception as e:
        st.error(f"Prediction error: {e}")
