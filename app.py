import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/api/v1/predict"

st.set_page_config(page_title="E-Commerce Product Recognizer", layout="centered")
st.title("AI E-Commerce Product Recognition")
st.caption("Upload a product image to classify its catalog category.")

uploaded_file = st.file_uploader("Choose a product image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Product", width=300)

    if st.button("Classify Product", type="primary"):
        with st.spinner("Running inference..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            try:
                response = requests.post(API_URL, files=files, timeout=15)
            except requests.exceptions.ConnectionError:
                st.error("Cannot reach FastAPI backend. Start it with: uvicorn api.main:app --reload")
                st.stop()

        if response.status_code != 200:
            st.error(f"Error ({response.status_code}): {response.json().get('detail', 'Unknown error')}")
        else:
            data = response.json()
            st.subheader(f"Predicted Category: {data['predicted_category']}")
            st.metric("Confidence", f"{data['confidence'] * 100:.1f}%", f"{data['inference_time_ms']} ms")

            if data["needs_manual_review"]:
                st.warning("Low confidence prediction (< 50%). Manual catalog review recommended.")

            st.write("### Top 3 Predictions")
            for item in data["top_3_predictions"]:
                st.write(f"**{item['category']}** — {item['confidence'] * 100:.1f}%")
                st.progress(min(max(item["confidence"], 0.0), 1.0))