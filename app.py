import streamlit as st
import pickle

st.title("📧 Spam Detection")

st.write("App Started Successfully")

try:
    st.write("Loading model...")

    model = pickle.load(open("models/spam_model.pkl", "rb"))

    st.write("Model Loaded")

    vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))

    st.write("Vectorizer Loaded")

    message = st.text_area("Enter message")

    if st.button("Predict"):

        transformed = vectorizer.transform([message])

        prediction = model.predict(transformed)

        if prediction[0] == 1:
            st.error("Spam")
        else:
            st.success("Not Spam")

except Exception as e:
    st.error(f"ERROR OCCURRED: {e}")