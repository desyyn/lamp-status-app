```markdown
# 💡 Lamp Status AI - Klasifikasi Status Lampu Bohlam

Aplikasi berbasis web interaktif yang dirancang menggunakan **Streamlit** untuk mendeteksi dan mengklasifikasikan status lampu bohlam (**ON/Menyala** atau **OFF/Mati**) berdasarkan unggahan gambar. Proyek ini dikembangkan sebagai bagian dari penilaian **UAS Machine Learning** pada peminatan Big Data & Kecerdasan Artifisial.

Aplikasi ini mengintegrasikan dua pendekatan arsitektur yang berbeda untuk perbandingan performa:
1. **Deep Learning:** Menggunakan arsitektur Pre-trained *EfficientNet-B0* (TensorFlow/Keras).
2. **Machine Learning Tradisional:** Menggunakan algoritma *Random Forest* (Scikit-Learn).

---

## 🚀 Fitur Utama

* **Dual-Architecture Selection:** Pengguna dapat memilih model klasifikasi (EfficientNet-B0 atau Random Forest) secara real-time melalui kontrol panel di sidebar.
* **Modern UI/UX Customization:** Tampilan antarmuka yang elegan dengan palet warna yang lembut, kartu metrik kustom, efek blur (*backdrop-filter*), dan tata letak responsif menggunakan CSS kustom.
* **Real-time Inference:** Proses prapemrosesan gambar otomatis dan kalkulasi skor keyakinan (*confidence score*) langsung setelah gambar diunggah.
* **Cached Model Loading:** Menggunakan decorator `@st.cache_resource` milik Streamlit untuk memastikan model hanya dimuat sekali ke memori, menghemat resource dan mempercepat prediksi berikutnya.

---

## 📊 Ringkasan Performa Model

Aplikasi ini menampilkan performa masing-masing model berdasarkan data pengujian langsung pada antarmuka:

| Metrik Evaluasi | EfficientNet-B0 (Deep Learning) | Random Forest (Machine Learning) |
| :--- | :---: | :---: |
| **Akurasi Data Uji** | 98.33% | 98.33% |
| **Presisi** | 100.00% | 96.77% |
| **Recall** | 96.67% | 100.00% |
| **F1-Score** | 98.31% | 98.36% |
| **Keterangan** | *Good Fit* | *Good Fit* (Depth: 20, Est: 200) |

---

## 🛠️ Struktur Kode & Alur Kerja

1. **Prapemrosesan Gambar (`224x224`):**
   * Mengubah gambar ke format RGB jika pengguna mengunggah gambar grayscale atau RGBA (PNG transparan).
   * Melakukan *resize* otomatis ke dimensi `224x224` piksel sesuai dengan standar input *EfficientNet-B0*.
2. **Proses Prediksi:**
   * **EfficientNet-B0:** Gambar dinormalisasi menggunakan fungsi `preprocess_input` bawaan Keras sebelum masuk ke proses prediksi probabilitas sigmoidal.
   * **Random Forest:** Matriks gambar diratakan (*flatten*) menjadi array 1-dimensi sebelum diprediksi oleh model *Pickle*.

---

## 📦 Prasyarat & Instalasi

Pastikan Anda sudah menginstal Python (disarankan versi 3.9 - 3.11) dan modul-modul berikut di lingkungan virtual Anda.

### 1. Kloning Repositori
```bash
git clone [https://github.com/username/lamp-status-ai.git](https://github.com/username/lamp-status-ai.git)
cd lamp-status-ai

```

### 2. Instal Dependensi

Buat file `requirements.txt` atau langsung instal melalui terminal:

```bash
pip install streamlit numpy opencv-python pillow tensorflow scikit-learn

```

### 3. File Model yang Dibutuhkan

Pembacaan model dilakukan secara lokal. Pastikan kedua file model hasil training ini berada di direktori akar (*root*) proyek:

* `model_efficientnetb0.keras` (Model TensorFlow)
* `best_model_random_forest.pkl` (Model Random Forest hasil serialize)

---

## 💻 Cara Menjalankan Aplikasi

Jalankan perintah berikut pada terminal atau command prompt Anda:

```bash
streamlit run app.py

```

Setelah berhasil dijalankan, buka tautan lokal yang muncul pada terminal (biasanya `http://localhost:8501`) di peramban web Anda.

---

## 👥 Kontribusi & Kredit

Proyek aplikasi ini dikembangkan untuk memenuhi tugas akhir semester:

* **Mata Kuliah:** Machine Learning
* **Peminatan:** Big Data & Kecerdasan Artifisial
* **Tahun:** 2026

© 2026 | Aplikasi Klasifikasi Lampu Bohlam. All Rights Reserved.

```

```