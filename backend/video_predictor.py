
# video_predictor.py

from pathlib import Path

import cv2
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASSES = ["fake", "real"]

video_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def load_video_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)

    checkpoint_path = BASE_DIR / "video_model.pth"

    state_dict = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


video_model = load_video_model()


def predict_video(video_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Could not open the uploaded video.")

    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    probability_sum = torch.zeros(2)
    frame_predictions = []
    frame_number = 0

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            # Analyze every 10th frame
            if frame_number % 10 == 0:
                frame_rgb = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                image = Image.fromarray(frame_rgb)
                image_tensor = (
                    video_transform(image)
                    .unsqueeze(0)
                    .to(DEVICE)
                )

                with torch.inference_mode():
                    outputs = video_model(image_tensor)
                    probabilities = torch.softmax(outputs, dim=1)

                probability_sum += probabilities[0].cpu()

                predicted_index = probabilities.argmax(dim=1).item()
                frame_predictions.append(predicted_index)

            frame_number += 1

    finally:
        cap.release()

    if not frame_predictions:
        raise ValueError("No video frames could be analyzed.")

    average_probabilities = probability_sum / len(frame_predictions)

    final_index = average_probabilities.argmax().item()
    prediction = CLASSES[final_index].upper()

    confidence = average_probabilities[final_index].item() * 100

    fake_frames = frame_predictions.count(0)
    real_frames = frame_predictions.count(1)

    return {
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "fake_frames": fake_frames,
        "real_frames": real_frames,
        "total_analyzed_frames": len(frame_predictions),
        "total_video_frames": total_video_frames
    }
