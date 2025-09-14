import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
from io import BytesIO
from ultralytics import YOLO

# 💅 Стилизация интерфейса
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css?family=Montserrat:400,600,700&display=swap');
    html, body, [class*="css"] {
        font-family: 'Montserrat', Arial, sans-serif !important;
        background-color: #F7F8FA;
        color: #111;
    }
    .indrive-logo {
        position: absolute;
        top: 1.2em;
        left: 1.2em;
        z-index: 9999;
        font-size: 2.2rem;
        font-weight: 700;
        display: flex;
        align-items: center;
    }
    .indrive-in {
        color: #fff;
        background: #2DD36F;
        border-radius: 8px;
        padding: 0.1em 0.3em;
        margin-right: 2px;
    }
    .indrive-drive {
        color: #2DD36F;
    }
    .main-title {
        font-size: 2rem;
        font-weight: 600;
        text-align: center;
        margin-top: 3em;
    }
    .subtitle {
        font-size: 1.1rem;
        text-align: center;
        margin-bottom: 2em;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="indrive-logo">'
    '<span class="indrive-in">In</span>'
    '<span class="indrive-drive">Drive</span>'
    '</div>',
    unsafe_allow_html=True
)

# 🚀 Загрузка модели
@st.cache_resource
def load_model():
    return YOLO("yolov8s.pt")  # Замените на путь к вашей кастомной модели

model = load_model()

# 🧠 Детекция повреждений
def detect_damage_and_cleanliness(image):
    if image.shape[0] > 2000 or image.shape[1] > 2000:
        image = cv2.resize(image, (1024, 768))

    results = model(image)
    annotated_image = image.copy()
    detected_labels = []

    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls)
            label = result.names[cls_id]
            conf = float(box.conf[0])
            detected_labels.append(f"{label} ({conf:.2f})")
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            label_lower = label.lower()
            if "dent" in label_lower:
                color = (255, 0, 0)
            elif "scratch" in label_lower or "damage" in label_lower:
                color = (0, 0, 255)
            elif "car" in label_lower or "vehicle" in label_lower:
                color = (255, 255, 255)
            else:
                color = (45, 211, 111)

            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 3)
            cv2.putText(annotated_image, f"{label} {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return annotated_image, detected_labels

# 🧼 Анализ чистоты
def analyze_cleanliness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray)
    if brightness < 80:
        return "🧼 The car looks dirty"
    elif brightness < 150:
        return "🧼 The car is moderately clean"
    else:
        return "🧼 The car looks clean"

# 📂 Интерфейс
st.set_page_config(page_title="AI Car Check for inDrive", layout="centered")
st.markdown('<div class="main-title">AI Car Damage & Cleanliness Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload a car photo to instantly check for damage and cleanliness using AI.</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader("Upload a car image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    try:
        with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
            tmp_file.write(uploaded_file.read())
            image_path = tmp_file.name

        image = cv2.imread(image_path)
        st.image(Image.open(image_path), caption="📷 Original Image", use_container_width=True)

        with st.spinner("🔍 Analyzing image..."):
            result_image, labels = detect_damage_and_cleanliness(image)
            cleanliness = analyze_cleanliness(image)

        st.image(result_image, caption="🖼 Detection Result", use_container_width=True)

        st.subheader("🔎 Detected Objects:")
        st.write(", ".join(set(labels)) if labels else "Nothing detected")

        st.subheader("🧼 Cleanliness Analysis:")
        st.write(cleanliness)

        with st.expander("📘 Color Legend"):
            st.markdown("""
            - 🟢 <span style="color:#2DD36F;font-weight:600;">Green</span> — Other objects  
            - 🔵 <span style="color:#255fff;font-weight:600;">Blue</span> — Dents  
            - 🔴 <span style="color:#ff2222;font-weight:600;">Red</span> — Scratches / Damage  
            - ⚪ <span style="color:#222;font-weight:600;">White</span> — Car  
            """, unsafe_allow_html=True)

        result_pil = Image.fromarray(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
        buf = BytesIO()
        result_pil.save(buf, format="PNG")
        byte_im = buf.getvalue()

        st.download_button(
            label="📥 Download Annotated Image",
            data=byte_im,
            file_name="annotated_result.png",
            mime="image/png"
        )

    except Exception as e:
        st.error(f"Error processing image: {e}")
else:
    st.info("📂 Please upload a car image for analysis.")
