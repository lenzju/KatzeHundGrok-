import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps
import numpy as np

# ────────────────────────────────────────────────
#   CACHE: Modell nur einmal laden (wichtig bei Streamlit!)
# ────────────────────────────────────────────────
@st.cache_resource
def load_teachable_model():
    try:
        model = load_model("keras_Model.h5", compile=False)
        return model
    except Exception as e:
        st.error(f"Modell konnte nicht geladen werden:\n{e}")
        st.info("Tipp: Versuche tensorflow==2.12.0  oder patch die h5-Datei (groups entfernen)")
        st.stop()

@st.cache_data
def load_labels():
    try:
        with open("labels.txt", "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        # Entfernt meistens "0 ", "1 " am Anfang
        class_names = [line.split(" ", 1)[1].strip() if " " in line else line for line in lines]
        return class_names
    except:
        st.warning("labels.txt nicht gefunden → verwende Standard-Namen")
        return ["Katze", "Hund"]


# ────────────────────────────────────────────────
#   Haupt-App
# ────────────────────────────────────────────────
st.title("Katze oder Hund? 🐱🐶")
st.write("Lade ein Bild hoch – das Modell sagt dir, ob es eine Katze oder ein Hund ist.")

model = load_teachable_model()
class_names = load_labels()

# Nur zwei Klassen erlaubt (sonst Warnung)
if len(class_names) != 2:
    st.warning(f"labels.txt hat {len(class_names)} Klassen – erwartet werden genau 2 (Katze/Hund)")

# Bild-Upload
uploaded_file = st.file_uploader("Bild auswählen (jpg, jpeg, png)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Bild anzeigen
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Hochgeladenes Bild", use_column_width=True)

    # ── Vorbereitung wie bei Teachable Machine ────────
    size = (224, 224)
    image_resized = ImageOps.fit(image, size, Image.Resampling.LANCZOS)

    # in Array umwandeln + normalisieren (-1 bis +1)
    image_array = np.asarray(image_resized)
    normalized = (image_array.astype(np.float32) / 127.5) - 1
    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    data[0] = normalized

    # ── Vorhersage ────────────────────────────────────
    with st.spinner("Analysiere Bild ..."):
        prediction = model.predict(data)
    
    index = np.argmax(prediction[0])
    confidence = float(prediction[0][index])   # 0.0 bis 1.0

    label = class_names[index] if index < len(class_names) else f"Klasse {index}"

    # ── Ergebnis schön darstellen ─────────────────────
    if confidence > 0.85:
        emoji = "😺" if "katze" in label.lower() else "🐕"
        st.success(f"**{label}** mit {confidence:.1%} Sicherheit {emoji}")
    elif confidence > 0.6:
        st.info(f"Wahrscheinlich **{label}** ({confidence:.1%})")
    else:
        st.warning(f"Unsicher … am ehesten **{label}** ({confidence:.1%}) – probier ein klareres Bild")

    # Alle Wahrscheinlichkeiten als kleine Tabelle
    probs = {class_names[i]: float(prediction[0][i]) for i in range(len(class_names))}
    st.markdown("**Wahrscheinlichkeiten:**")
    st.json(probs)   # oder st.bar_chart(probs) wenn du magst

else:
    st.info("Bitte lade ein Bild hoch ↑")

st.markdown("---")
st.caption("Modell: Teachable Machine • App: Streamlit • TensorFlow/Keras")
