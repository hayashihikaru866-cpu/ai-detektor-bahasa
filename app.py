import joblib
import numpy as np
import streamlit as st

# Konfigurasi halaman web
st.set_page_config(page_title="AI Detektor Bahasa", page_icon="🌐")

# Memuat model dan vectorizer yang sudah dilatih
model = joblib.load("model_bahasa.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Tampilan Antarmuka (UI)
st.title("🌐 Aplikasi Pendeteksi Bahasa Otomatis")
st.caption("By Amir Mizaj Zanjabila Mifkar")
st.write(
    "Masukkan kalimat dalam bahasa apa saja (Inggris, Spanyol, Prancis, Jerman, Arab, Jepang, dll.), lalu sistem akan menebaknya."
)

# Kotak input teks
input_teks = st.text_area(
    "Ketik atau tempel kalimat di sini:",
    height=120,
    placeholder="Contoh: Bonjour tout le monde, comment ça va?",
)

# Tombol prediksi
if st.button("Deteksi Bahasa", type="primary"):
    if input_teks.strip() == "":
        st.warning("Silakan masukkan teks terlebih dahulu!")
    else:
        # Ubah teks input menjadi angka menggunakan vectorizer yang sama
        teks_vektor = vectorizer.transform([input_teks])

        # Prediksi bahasa dan tingkat keyakinannya (probabilitas)
        hasil_bahasa = model.predict(teks_vektor)[0]
        probabilitas = model.predict_proba(teks_vektor)
        tingkat_keyakinan = np.max(probabilitas) * 100

        # Tampilkan hasil
        st.success(f"Bahasa Terdeteksi: **{hasil_bahasa}**")
        st.info(f"Tingkat Keyakinan Sistem: **{tingkat_keyakinan:.2f}%**")