# from flask import Flask, request, jsonify
# from flask_cors import CORS
# from werkzeug.utils import secure_filename

# from pathlib import Path
# import tempfile
# import os

# from model import predict_image
# from video_predictor import predict_video

# app = Flask(__name__)
# CORS(app)

# IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
# VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}



# @app.route("/predict", methods=["POST"])
# def predict():

#     if "file" not in request.files:
#         return jsonify({"error": "No file uploaded"}), 400

#     print("Request method:", request.method)
#     print("Content type:", request.content_type)
#     print("Received files:", request.files)
#     print("Received form data:", request.form)

#     uploaded_file = request.files["file"]

#     if uploaded_file.filename == "":
#         return jsonify({"error": "No file selected"}), 400

#     filename = secure_filename(uploaded_file.filename)
#     extension = Path(filename).suffix.lower()

#     if extension not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
#         return jsonify({"error": "Unsupported file type"}), 400

#     temp_path = None

#     try:
#         with tempfile.NamedTemporaryFile(
#             suffix=extension,
#             delete=False
#         ) as temp_file:

#             temp_path = temp_file.name
#             uploaded_file.save(temp_path)

#         if extension in IMAGE_EXTENSIONS:
#             prediction, confidence = predict_image(temp_path)

#             result = {
#                 "prediction": prediction,
#                 "confidence": round(float(confidence) * 100, 2),
#                 "media_type": "image"
#             }

#         else:
#             result = predict_video(temp_path)
#             result["media_type"] = "video"

#         return jsonify(result), 200

#     except Exception as error:
#         return jsonify({"error": str(error)}), 500

#     finally:
#         if temp_path and os.path.exists(temp_path):
#             os.remove(temp_path)


# if __name__ == "__main__":
#     app.run(debug=True, port=5000)
import os
import tempfile

import torch
import torch.nn as nn
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError
from torchvision import models

# The model files are loaded by relative path, so work from this folder.
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Loads video_model.pth once, at startup.
from video_predictor import classes, device, predict_video, transform


def load_image_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(torch.load("image_model.pth", map_location=device))
    model.to(device)
    model.eval()
    return model


image_model = load_image_model()

app = Flask(__name__)
CORS(app)  # the HTML page runs on a different origin
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100 MB upload limit


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify({"error": "No image uploaded"}), 400

    try:
        image = Image.open(file.stream).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "Could not read this image"}), 400

    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = torch.softmax(image_model(tensor), dim=1)
        confidence, index = torch.max(probabilities, dim=1)

    return jsonify({
        "prediction": classes[index.item()],
        "confidence": round(confidence.item() * 100, 2),
    })


@app.route("/predict-video", methods=["POST"])
def predict_video_route():
    file = request.files.get("video")
    if file is None or file.filename == "":
        return jsonify({"error": "No video uploaded"}), 400

    # OpenCV needs a file on disk. Never use the uploaded name as the path.
    suffix = os.path.splitext(file.filename)[1].lower()
    if suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
        return jsonify({"error": "Unsupported video format"}), 400

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "upload" + suffix)
        file.save(path)
        result = predict_video(path)

    if "error" in result:
        return jsonify(result), 400
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000,
            debug=os.environ.get("FLASK_DEBUG") == "1")