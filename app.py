import os
import numpy as np
from PIL import Image
import streamlit as st
from cnn_model import build_cnn_model, prediksi_citra_asli
from fuzzy_mamdani import hitung_kesegaran_fuzzy, inisialisasi_fuzzy
from mlp_model import inisialisasi_dan_latih_mlp, prediksi_kesegaran_mlp

st.set_page_config(page_title="Deteksi Kesegaran Ikan", page_icon="🐟", layout="wide")

@st.cache_resource
def load_all_models():
    m_mata = build_cnn_model('models/eye_model.h5')
    m_insang = build_cnn_model('models/gill_model.h5')
    f_sim = inisialisasi_fuzzy()
    m_mlp, loss_hist, x_train_mlp = inisialisasi_dan_latih_mlp()
    return m_mata, m_insang, f_sim, m_mlp, loss_hist, x_train_mlp

model_mata, model_insang, simulasi_fuzzy, model_mlp, loss_history, X_train_mlp = load_all_models()

st.title('🐟 Sistem Deteksi Kesegaran Ikan (Hybrid AI)')
st.caption('Arsitektur: **CNN (Feature Extraction)** → **Fuzzy Logic Mamdani** & **Multilayer Perceptron (MLP)**')

col_up1, col_up2 = st.columns(2)
with col_up1:
    uploaded_mata = st.file_uploader('1. Unggah Foto Mata Ikan', type=['jpg', 'jpeg', 'png'])
with col_up2:
    uploaded_insang = st.file_uploader('2. Unggah Foto Insang Ikan', type=['jpg', 'jpeg', 'png'])

if uploaded_mata is not None and uploaded_insang is not None:
    col_img1, col_img2 = st.columns(2)
    with col_img1:
        st.image(uploaded_mata, caption='Citra Mata Ikan', use_column_width=True)
    with col_img2:
        st.image(uploaded_insang, caption='Citra Insang Ikan', use_column_width=True)

    if st.button('🔍 Analisis Kesegaran Ikan', type='primary', use_container_width=True):
        path_mata = 'temp_mata.png'
        path_insang = 'temp_insang.png'

        with open(path_mata, 'wb') as f:
            f.write(uploaded_mata.getbuffer())
        with open(path_insang, 'wb') as f:
            f.write(uploaded_insang.getbuffer())

        # Ekstraksi fitur citra ke array NumPy untuk inspeksi
        arr_mata = np.array(Image.open(path_mata).convert('RGB').resize((224, 224)), dtype=np.float32) / 255.0
        arr_insang = np.array(Image.open(path_insang).convert('RGB').resize((224, 224)), dtype=np.float32) / 255.0

        # Tahap 1: Prediksi CNN (0 - 100)
        skor_mata = float(prediksi_citra_asli(model_mata, path_mata)) * 100.0
        skor_insang = float(prediksi_citra_asli(model_insang, path_insang)) * 100.0

        # Tahap 2A: Keputusan Fuzzy Mamdani
        skor_fuzzy, kat_fuzzy = hitung_kesegaran_fuzzy(simulasi_fuzzy, skor_mata, skor_insang)

        # Tahap 2B: Keputusan MLP (Multilayer Perceptron)
        skor_mlp, kat_mlp, vektor_mlp = prediksi_kesegaran_mlp(model_mlp, skor_mata, skor_insang)

        # Bersihkan file sementara
        if os.path.exists(path_mata):
            os.remove(path_mata)
        if os.path.exists(path_insang):
            os.remove(path_insang)

        st.divider()
        st.subheader('📊 Hasil Ekstraksi Fitur Visual (CNN)')
        m1, m2 = st.columns(2)
        m1.metric('Skor Kejernihan Mata', f'{skor_mata:.2f} / 100')
        m2.metric('Skor Kemerahan Insang', f'{skor_insang:.2f} / 100')

        st.subheader('⚖️ Perbandingan Keputusan Akhir')
        res1, res2 = st.columns(2)

        with res1:
            st.markdown('#### 1. Metode CNN + Fuzzy Mamdani')
            st.metric('Skor Kesegaran (Defuzzifikasi)', f'{skor_fuzzy:.2f}%')
            if kat_fuzzy.upper() == 'SEGAR':
                st.success(f'Status: **{kat_fuzzy.upper()}**')
            else:
                st.error(f'Status: **{kat_fuzzy.upper()}**')

        with res2:
            st.markdown('#### 2. Metode CNN + MLP (Neural Network)')
            st.metric('Probabilitas Kesegaran (Sigmoid)', f'{skor_mlp:.2f}%')
            if kat_mlp == 'SEGAR':
                st.success(f'Status: **{kat_mlp}**')
            else:
                st.error(f'Status: **{kat_mlp}**')

        # Panel Teknis untuk Presentasi di Depan Dosen
        with st.expander('🔬 Inspeksi Teknis: Data NumPy, Bobot & Kurva Pelatihan (Mode Presentasi)'):
            st.markdown('**1. Input Layer CNN (Vektor/Matriks Intensitas Piksel NumPy)**')
            st.write(f'- Dimensi Array Citra Mata: `{arr_mata.shape}` | Tipe Data: `{arr_mata.dtype}`')
            st.write(f'- Sampel Nilai Intensitas Piksel (5 piksel pertama kanal Red): `{np.round(arr_mata[0, :5, 0], 3)}`')

            st.markdown('**2. Input Layer MLP & Fuzzy (Vektor Numerik NumPy)**')
            st.write(f'- Vektor Input MLP (`shape {vektor_mlp.shape}`): `{np.round(vektor_mlp, 4)}`')
            st.write(f'- Total Parameter Terlatih pada MLP (Weights + Bias): `{model_mlp.count_params()} parameter`')

            st.markdown('**3. Grafik Penurunan Error (Loss) Pelatihan MLP (200 Epoch)**')
            st.line_chart(loss_history)