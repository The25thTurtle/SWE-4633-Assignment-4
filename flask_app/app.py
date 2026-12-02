from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from PIL import Image, UnidentifiedImageError
import numpy as np
import io

app = Flask(__name__)

# Limit uploads to 5 MB
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

# Load the trained model once Flask starts
model = load_model("cat_dog_model.keras")

@app.route("/")
def home():
    return load_model("cat_dog_model.keras")

@app.route("/predict", methods=["POST"])
def predict():

    # Check whether an image was uploaded
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        # Read uploaded image into memory
        image_bytes = file.read()

        if not image_bytes:
            return jsonify({"error": "Empty file"}), 400

        # Verify that the uploaded file is a valid image
        image = Image.open(io.BytesIO(image_bytes))
        image.verify()

        # Reopen after verification
        image = Image.open(io.BytesIO(image_bytes))

        # Convert image to RGB
        image = image.convert("RGB")

        # Resize to match the model's input dimensions
        image = image.resize((256, 256))

        # Convert image to NumPy array
        image_array = np.array(image, dtype=np.float32)

        # Normalize pixel values from 0-255 to 0-1
        image_array = image_array / 255.0

        # Add batch dimension
        image_array = np.expand_dims(image_array, axis=0)

    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify({"error": "Invalid or corrupted image"}), 400

    # Make prediction
    prediction = model.predict(image_array, verbose=0)[0][0]

    # Determine the label
    if prediction >= 0.5:
        label = "dog"
        confidence = float(prediction)
    else:
        label = "cat"
        confidence = float(1 - prediction)

    # Return prediction to the client
    return jsonify({
        "label": label,
        "confidence": round(confidence, 4)
    })

if __name__ == "__main__":
    app.run(debug=True)