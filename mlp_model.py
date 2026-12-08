import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input

def inisialisasi_dan_latih_mlp():
    # Dataset NumPy [skor_mata, skor_insang] (normalisasi 0.0 - 1.0)
    # Mencakup kondisi segar, tidak segar, dan kasus batas (ambang)
    X_train = np.array([
        [0.95, 0.92], [0.90, 0.88], [0.85, 0.86], [0.80, 0.82],
        [0.78, 0.75], [0.72, 0.74], [0.68, 0.70], [0.65, 0.65], # Kelas 1: SEGAR
        [0.60, 0.45], [0.45, 0.60], [0.55, 0.40], [0.50, 0.50], # Kelas 0: TIDAK SEGAR (Batas)
        [0.45, 0.40], [0.35, 0.30], [0.25, 0.20], [0.15, 0.18], [0.10, 0.12] # Kelas 0: TIDAK SEGAR
    ], dtype=np.float32)

    y_train = np.array([
        1, 1, 1, 1, 1, 1, 1, 1,
        0, 0, 0, 0, 0, 0, 0, 0, 0
    ], dtype=np.float32)

    tf.random.set_seed(42)
    model = Sequential([
        Input(shape=(2,), name="Input_Layer_Fitur"),
        Dense(16, activation='relu', name="Hidden_Layer_1_ReLU"),
        Dense(8, activation='relu', name="Hidden_Layer_2_ReLU"),
        Dense(1, activation='sigmoid', name="Output_Layer_Sigmoid")
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    history = model.fit(X_train, y_train, epochs=200, verbose=0)
    return model, history.history['loss'], X_train

def prediksi_kesegaran_mlp(mlp_model, skor_mata, skor_insang):
    # Konversi skor 0-100 menjadi vektor input NumPy (1, 2)
    vektor_input = np.array([[skor_mata / 100.0, skor_insang / 100.0]], dtype=np.float32)
    probabilitas = float(mlp_model.predict(vektor_input, verbose=0)[0][0])

    skor_persen = probabilitas * 100.0
    kategori = "SEGAR" if probabilitas >= 0.5 else "TIDAK SEGAR"
    return skor_persen, kategori, vektor_input