import streamlit as tf_st
import numpy as np
import cv2
import pickle
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input

# ==========================================================================================
# CONFIGURATION & PAGE LAYOUT
# ==========================================================================================
tf_st.set_page_config(
    page_title="Lamp Status AI | UAS ML",
    page_icon="💡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================================================
# CUSTOM CSS WITH SOFTER, ELEGANT COLOR PALETTE
# ==========================================================================================
custom_css = """
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Menghilangkan latar belakang putih pada header bawaan Streamlit */
    [data-testid="stHeader"] {
        background-color: rgba(0, 0, 0, 0) !important;
        background: transparent !important;
    }
    
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #E7CCCC 0%, #EDE8DC 100%);
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #A5B68D 0%, #C1CFA1 100%);
        border-radius: 0 24px 24px 0;
        box-shadow: 4px 0 24px rgba(0,0,0,0.06);
    }
    [data-testid="stSidebar"] .sidebar-content {
        color: #2C3E2F;
    }
    [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stSidebar"] .stRadio label,
    [data-testid="stSidebar"] .stSubheader {
        color: #2C3E2F !important;
    }
    [data-testid="stSidebar"] .stRadio > div {
        background-color: rgba(255, 255, 255, 0.4);
        border-radius: 16px;
        padding: 14px;
        backdrop-filter: blur(4px);
        border: 1px solid rgba(255, 255, 255, 0.3);
    }
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3 {
        color: #2C3E2F !important;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    
    /* Sidebar Performance Card kustom */
    .perf-card {
        background: rgba(255, 255, 255, 0.5);
        border-radius: 16px;
        padding: 16px;
        border: 1px solid rgba(255,255,255,0.4);
    }
    .perf-status {
        display: inline-block;
        background: #4A5B3A;
        color: white;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
        margin-bottom: 10px;
    }
    .perf-card ul {
        margin: 0;
        padding-left: 20px;
        color: #2C3E2F;
        font-size: 0.9rem;
    }
    .perf-card li {
        margin-bottom: 4px;
    }
    
    /* Headings */
    h1, h2, h3, h4 {
        color: #4A5B3A;
        font-weight: 600;
        letter-spacing: -0.3px;
    }
    
    .main-title {
        font-size: 42px;
        font-weight: 700;
        text-align: center;
        color: #4A5B3A;
        margin-top: 1rem;
        background: linear-gradient(120deg, #4A5B3A, #6B8C54);
        background-clip: text;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -1px;
    }
    .subtitle {
        font-size: 15px;
        text-align: center;
        color: #5C6E4D;
        margin-bottom: 35px;
        font-weight: 500;
        background: rgba(255,255,255,0.5);
        display: inline-block;
        padding: 6px 20px;
        border-radius: 40px;
        backdrop-filter: blur(4px);
        border: 1px solid rgba(255,255,255,0.3);
    }
    
    /* Card styling */
    .metric-card {
        background: rgba(255,255,255,0.7);
        backdrop-filter: blur(8px);
        padding: 1.2rem 1rem;
        border-radius: 20px;
        text-align: center;
        box-shadow: 0 8px 20px rgba(0,0,0,0.03);
        transition: all 0.25s ease;
        border: 1px solid rgba(165,182,141,0.2);
        margin-top: 1rem;
    }
    .metric-card:hover {
        transform: translateY(-3px);
        background: rgba(255,255,255,0.85);
        box-shadow: 0 12px 24px rgba(0,0,0,0.06);
    }
    .metric-card strong {
        color: #6B8C54;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        display: block;
        margin-bottom: 4px;
    }
    .metric-card span {
        color: #3D4A30;
        font-weight: 700;
        font-size: 1.3rem;
    }
    
    /* File uploader container */
    .stFileUploader {
        background-color: rgba(255,255,255,0.45);
        backdrop-filter: blur(4px);
        border-radius: 20px;
        padding: 1rem;
        border: 1px dashed #A5B68D;
    }
    
    /* Progress bar custom color */
    .stProgress > div > div {
        background: linear-gradient(90deg, #A5B68D, #6B8C54);
        border-radius: 10px;
    }
    .stProgress > div {
        background-color: rgba(255,255,255,0.4);
        border-radius: 10px;
    }
    
    /* Info Alert Box Override */
    div[data-testid="stAlert"] {
        background-color: rgba(255, 255, 255, 0.4);
        backdrop-filter: blur(4px);
        border: 1px solid rgba(165,182,141,0.3);
        border-left: 5px solid #A5B68D;
        border-radius: 16px;
    }
    div[data-testid="stAlert"] p {
        color: #4A5B3A !important;
        font-weight: 500;
    }
    
    /* Divider */
    hr {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, rgba(231,204,204,0.2), #C1CFA1, rgba(231,204,204,0.2));
        margin: 1.5rem 0;
    }
    
    /* Image container modern look */
    [data-testid="stImage"] img {
        border-radius: 16px !important;
        box-shadow: 0 10px 25px rgba(0,0,0,0.05) !important;
    }
</style>
"""

tf_st.markdown(custom_css, unsafe_allow_html=True)

# Title and subtitle
tf_st.markdown('<div class="main-title">💡 LAMP STATUS AI</div>', unsafe_allow_html=True)
tf_st.markdown('<div style="text-align: center;"><div class="subtitle">EfficientNet-B0 · Random Forest · Real‑time Inference</div></div>', unsafe_allow_html=True)

# ==========================================================================================
# CACHING MODEL LOADERS
# ==========================================================================================
@tf_st.cache_resource
def load_efficientnet_model():
    try:
        return tf.keras.models.load_model('model_efficientnetb0.keras')
    except Exception as e:
        tf_st.error(f"⚠️ Gagal memuat model EfficientNet: {e}")
        return None

@tf_st.cache_resource
def load_random_forest_model():
    try:
        with open('best_model_random_forest.pkl', 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        tf_st.error(f"⚠️ Gagal memuat model Random Forest: {e}")
        return None

effnet_model = load_efficientnet_model()
rf_model = load_random_forest_model()

# ==========================================================================================
# SIDEBAR CONTROL PANEL
# ==========================================================================================
with tf_st.sidebar:
    tf_st.markdown("## ⚙️ KONTROL")
    selected_model_type = tf_st.radio(
        "Pilih Arsitektur Model:",
        ("EfficientNet-B0 (Deep Learning)", "Random Forest (Machine Learning)"),
        index=0,
        help="Pilih model yang akan digunakan untuk prediksi"
    )
    tf_st.markdown("---")
    tf_st.markdown("### 📊 PERFORMA")
    
    if selected_model_type == "EfficientNet-B0 (Deep Learning)":
        tf_st.markdown("""
        <div class="perf-card">
            <span class="perf-status">GOOD FIT</span>
            <ul>
                <li><strong>Test Acc:</strong> 98.33%</li>
                <li><strong>Precision:</strong> 100.00%</li>
                <li><strong>Recall:</strong> 96.67%</li>
                <li><strong>F1:</strong> 98.31%</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    else:
        tf_st.markdown("""
        <div class="perf-card">
            <span class="perf-status">GOOD FIT</span>
            <ul>
                <li><strong>Best params:</strong> Depth 20, Est 200</li>
                <li><strong>Test Acc:</strong> 98.33%</li>
                <li><strong>Precision:</strong> 96.77%</li>
                <li><strong>Recall:</strong> 100.00%</li>
                <li><strong>F1:</strong> 98.36%</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
    tf_st.markdown("---")
    tf_st.caption("**UAS Machine Learning**  \nPeminatan Big Data & Kecerdasan Artifisial")

# ==========================================================================================
# MAIN INTERACTIVE CONTENT
# ==========================================================================================
col_upload, col_prediction = tf_st.columns([1, 1], gap="large")

with col_upload:
    tf_st.markdown("### 📤 INPUT GAMBAR")
    uploaded_file = tf_st.file_uploader("Unggah foto lampu bohlam (JPG/PNG):", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image_pil = Image.open(uploaded_file)
        tf_st.image(image_pil, caption="Gambar yang diunggah", use_container_width=True)

with col_prediction:
    tf_st.markdown("### 🖥️ HASIL PREDIKSI")
    if uploaded_file is not None:
        # Preprocessing
        img_array = np.array(image_pil)
        if len(img_array.shape) == 2:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
        elif img_array.shape[2] == 4:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
        img_resized = cv2.resize(img_array, (224, 224))

        with tf_st.spinner("Model sedang menganalisis gambar..."):
            if "EfficientNet-B0" in selected_model_type:
                if effnet_model is not None:
                    img_ready = img_resized.astype("float32")
                    img_ready = np.expand_dims(img_ready, axis=0)
                    img_ready = preprocess_input(img_ready)
                    prediction_prob = effnet_model.predict(img_ready, verbose=0)[0][0]
                    class_label = "ON (Menyala)" if prediction_prob > 0.5 else "OFF (Mati)"
                    confidence = prediction_prob if prediction_prob > 0.5 else (1.0 - prediction_prob)
                else:
                    tf_st.error("Model EfficientNet tidak tersedia.")
                    class_label, confidence = None, None
            else:
                if rf_model is not None:
                    img_flat = img_resized.reshape(1, -1).astype("uint8")
                    class_idx = rf_model.predict(img_flat)[0]
                    prob_array = rf_model.predict_proba(img_flat)[0]
                    class_label = "ON (Menyala)" if class_idx == 1 else "OFF (Mati)"
                    confidence = prob_array[class_idx]
                else:
                    tf_st.error("Model Random Forest tidak tersedia.")
                    class_label, confidence = None, None

        if class_label is not None:
            status_color = "🟢" if "ON" in class_label else "⚫"
            tf_st.markdown(f"#### {status_color} Status: **{class_label}**")
            
            tf_st.write(f"**Confidence Score:** `{confidence*100:.2f}%`")
            tf_st.progress(float(confidence))
            
            col1, col2 = tf_st.columns(2)
            with col1:
                tf_st.markdown(f"""
                <div class="metric-card">
                    <strong>ARSITEKTUR</strong>
                    <span>{'EfficientNet-B0' if 'EfficientNet' in selected_model_type else 'Random Forest'}</span>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                tf_st.markdown(f"""
                <div class="metric-card">
                    <strong>PROBABILITAS</strong>
                    <span>{confidence:.4f}</span>
                </div>
                """, unsafe_allow_html=True)
        else:
            tf_st.warning("Prediksi gagal. Periksa kembali model atau file gambar.")
    else:
        tf_st.info("👈 Unggah gambar lampu di panel kiri untuk memulai prediksi.")

# ==========================================================================================
# FOOTER
# ==========================================================================================
tf_st.markdown("---")
tf_st.caption("© 2026 | Aplikasi Klasifikasi Lampu Bohlam | Peminatan Big Data")