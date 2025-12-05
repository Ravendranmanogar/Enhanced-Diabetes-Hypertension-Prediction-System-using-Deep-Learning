import os
import io
import numpy as np
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import tensorflow as tf
from PIL import Image, ImageDraw, ImageEnhance

app = Flask(__name__)
CORS(app)

# ---------------- CONFIGURATION ----------------
SEG_MODEL_PATH = "model.h5"  # U-Net
DISEASE_MODEL_PATH = "dhn_multilabel_model_v2.h5"  # multi-label: [N, D, H]

IMG_SIZE_SEG = (256, 256)
IMG_SIZE_DISEASE = (224, 224)

# ---------------- LOAD MODELS ------------------
print("⏳ Loading AI models...")

seg_model = tf.keras.models.load_model(SEG_MODEL_PATH) if os.path.exists(SEG_MODEL_PATH) else None
if seg_model is not None:
    print("✅ Segmentation model loaded.")
else:
    print("⚠ Segmentation model NOT found. Segmentation will be skipped.")

if os.path.exists(DISEASE_MODEL_PATH):
    disease_model = tf.keras.models.load_model(DISEASE_MODEL_PATH)
    print("✅ Disease prediction model loaded.")
else:
    print("❌ Disease model NOT found!")
    disease_model = None


# ---------------- PREPROCESSING ---------------
def preprocess_for_segmentation(img):
    img = img.convert("RGB").resize(IMG_SIZE_SEG)
    img = ImageEnhance.Contrast(img).enhance(3.0)
    arr = np.array(img) / 255.0
    return np.expand_dims(arr, axis=0)


def preprocess_for_disease(img):
    img = img.convert("RGB").resize(IMG_SIZE_DISEASE)
    arr = np.array(img) / 255.0
    return np.expand_dims(arr, axis=0)


# ---------------- MAIN ENDPOINT ---------------
@app.route("/analyze", methods=["POST"])
def analyze():

    if disease_model is None:
        return jsonify({"error": "Disease model not loaded"}), 500

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    try:
        file = request.files["file"]
        original_image = Image.open(file.stream)

        # ---------- 1) SEGMENTATION ----------
        if seg_model is not None:
            seg_input = preprocess_for_segmentation(original_image)
            seg_pred = seg_model.predict(seg_input)[0]
            seg_pred = np.squeeze(seg_pred)

            visual_map = np.power(seg_pred, 0.5)
            visual_img = (visual_map * 255).astype(np.uint8)

            binary_mask = (seg_pred > 0.25).astype(np.uint8)
            density = (np.sum(binary_mask) / (256 * 256)) * 100
        else:
            visual_img = np.array(original_image.convert("RGB").resize(IMG_SIZE_SEG))
            density = None

        # ---------- 2) DISEASE PREDICTION ----------
        disease_input = preprocess_for_disease(original_image)
        p_normal, p_diab, p_hyper = disease_model.predict(disease_input)[0]

        print("\n--- RAW PROBABILITIES [N, D, H] ---")
        print(f"Normal      : {p_normal*100:.2f}%")
        print(f"Diabetes    : {p_diab*100:.2f}%")
        print(f"Hypertension: {p_hyper*100:.2f}%")
        print("-----------------------------------\n")

        probs = [p_normal, p_diab, p_hyper]
        CLASS_NAMES = ["Normal", "Diabetes", "Hypertension"]
        positive_labels = []

        # --- Smart clinical decision rules ---
        # Rule 1: Normal highest & ≥ 0.50 → Normal only
        if p_normal >= 0.50 and p_normal > p_diab and p_normal > p_hyper:
            positive_labels = [("Normal", p_normal)]

        # Rule 2: D + H present together (difference <= 6%)
        elif abs(p_diab - p_hyper) <= 0.06 and p_diab >= 0.30 and p_hyper >= 0.30:
            positive_labels = [("Diabetes", p_diab), ("Hypertension", p_hyper)]

        # Rule 3: otherwise → single highest label
        else:
            max_idx = int(np.argmax(probs))
            positive_labels = [(CLASS_NAMES[max_idx], probs[max_idx])]

        # ---------- Build diagnosis text ----------
        diagnosis = " | ".join([f"{name}: {prob*100:.1f}%" for name, prob in positive_labels])

        color = "#00ff00" if (len(positive_labels) == 1 and positive_labels[0][0] == "Normal") else "#ff3333"

        # ---------- 3) BUILD RESULT IMAGE ----------
        if visual_img.ndim == 2:
            result_img = Image.fromarray(visual_img, mode="L").convert("RGB")
        else:
            result_img = Image.fromarray(visual_img).convert("RGB")

        draw = ImageDraw.Draw(result_img)

        box_height = 70 if density is not None else 50
        draw.rectangle([(5, 5), (310, 5 + box_height)], fill="black", outline="white")

        text = f"Diagnosis: {diagnosis}"
        if density is not None:
            text += f"\nVessel Density: {density:.2f}%"

        draw.text((10, 10), text, fill=color)

        # ---------- RETURN IMAGE ----------
        img_io = io.BytesIO()
        result_img.save(img_io, format="PNG")
        img_io.seek(0)
        return send_file(img_io, mimetype="image/png")

    except Exception as e:
        print("SERVER ERROR:", e)
        return jsonify({"error": str(e)}), 500


# ---------------- RUN APP ----------------------
if __name__ == "__main__":
    app.run(port=5000, debug=True)
