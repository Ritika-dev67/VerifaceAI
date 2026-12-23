# model.py

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path

# Select CPU or GPU
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Class labels
# Verify this mapping against your training dataset.
classes = ["fake", "real"]

# Image preprocessing
# This currently follows the normalization in your video_predictor.py.
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load trained image model
def load_model():

    model = models.resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        2
    )

    model_path = Path(__file__).resolve().parent / "image_model.pth"

    state_dict = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model = model.to(device)

    model.eval()

    return model


# Load model once when Python starts
my_model = load_model()


# Predict uploaded image
def predict_image(file_path):

    image = Image.open(file_path).convert("RGB")

    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(device)

    with torch.inference_mode():

        outputs = my_model(image_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted_class = torch.max(
            probabilities,
            dim=1
        )

    prediction = classes[predicted_class.item()]

    confidence = confidence.item()

    return prediction, confidence


# Main prediction function
def predict_media(file_path):

    return predict_image(file_path)


