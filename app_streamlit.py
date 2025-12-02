import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Klasifikasi Level Coding Siswa",
    layout="centered"
)

st.title("Klasifikasi Level Coding Siswa")
st.write("Masukkan data siswa untuk memprediksi level coding mereka.")

# Load model
model = joblib.load("model_Klasifikasi_Level_Coding_Siswa.joblib")

# Input form
hours = st.number_input("Hours Coding Daily", min_value=0.0, max_value=24.0, step=0.5)
language = st.selectbox("Preferred Language", ["Python", "C++", "JavaScript", "Java", "PHP", "Go"])
typing = st.number_input("Typing Speed (WPM)", min_value=0, max_value=200, step=1)
import_use = st.selectbox("Import Usage", ["Yes", "No"])
oop_use = st.selectbox("OOP Usage", ["Yes", "No"])

# Buat DataFrame untuk prediksi
data_baru = pd.DataFrame([{
    "hours_coding_daily": hours,
    "preferred_language": language,
    "typing_speed": typing,
    "import_usage": import_use,
    "oop_usage": oop_use
}])

# Tombol prediksi
if st.button("Prediksi Level"):
    prediksi = model.predict(data_baru)[0]
    proba = model.predict_proba(data_baru)[0].max()

    st.success(f"Model memprediksi: **{prediksi}**")
    st.info(f"Tingkat keyakinan model: **{proba*100:.2f}%**")

    st.write("---")
    st.write("### Data yang diinputkan:")
    st.dataframe(data_baru)
