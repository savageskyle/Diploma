"""Live emotion recognition demo: webcam/video -> face detection -> emotion classifier.

This phase intentionally has no robot_scene/voice wiring yet (see CLAUDE.md
phase plan) — it only proves perception works end to end: face detection,
preprocessing, classification, temporal stabilization, and an on-screen
overlay with the predicted emotion and confidence.
"""
import argparse
import collections
import logging
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options as base_options_module
from torchvision import transforms

import robot_scene
import voice

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODELS_DIR / "base_model_best.pth"
FACE_DETECTOR_MODEL_PATH = MODELS_DIR / "blaze_face_short_range.tflite"

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
STABILIZATION_WINDOW = 10
STABLE_VOTE_THRESHOLD = 6  # how many of the last STABILIZATION_WINDOW frames must agree

# How long an emotion must be continuously held before the robot reacts. The
# first reaction after the hold plays both the gesture and a phrase; while
# the same emotion keeps holding, only the phrase repeats every interval —
# the gesture only replays once the emotion changes and is held again.
EMOTION_HOLD_SECONDS = 7.0


# ================================
# Model architecture — copied byte-for-byte from train.py so that
# load_state_dict() on models/base_model_best.pth lines up exactly.
# ================================
class AttentionBlock(nn.Module):
    def __init__(self, in_channels):
        super(AttentionBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.conv2 = nn.Conv2d(in_channels // 8, in_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_pool = F.adaptive_avg_pool2d(x, 1)
        attention = self.conv1(avg_pool)
        attention = F.relu(attention)
        attention = self.conv2(attention)
        attention = self.sigmoid(attention)
        return x * attention


class EmotionRecognitionNet(nn.Module):
    def __init__(self, num_classes=7, dropout_rate=0.3):
        super(EmotionRecognitionNet, self).__init__()

        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.block1 = self._make_block(32, 64)
        self.pool1 = nn.MaxPool2d(2)

        self.block2 = self._make_block(64, 128)
        self.attention2 = AttentionBlock(128)
        self.pool2 = nn.MaxPool2d(2)

        self.block3 = self._make_block(128, 256)
        self.attention3 = AttentionBlock(256)
        self.pool3 = nn.MaxPool2d(2)

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(256, 128)
        self.dropout2 = nn.Dropout(dropout_rate * 0.5)
        self.fc2 = nn.Linear(128, num_classes)

        self._initialize_weights()

    def _make_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)

        x = self.block1(x)
        x = self.pool1(x)

        x = self.block2(x)
        x = self.attention2(x)
        x = self.pool2(x)

        x = self.block3(x)
        x = self.attention3(x)
        x = self.pool3(x)

        x = self.global_pool(x)
        x = torch.flatten(x, 1)

        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)

        return x


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EmoRobot live emotion recognition")
    parser.add_argument(
        "--source",
        default="webcam",
        help="'webcam' for the default camera, or a path to a video file",
    )
    return parser.parse_args()


def open_capture(source: str) -> cv2.VideoCapture:
    if source == "webcam":
        return cv2.VideoCapture(0)
    return cv2.VideoCapture(source)


def build_face_detector() -> vision.FaceDetector:
    base_options = base_options_module.BaseOptions(model_asset_path=str(FACE_DETECTOR_MODEL_PATH))
    options = vision.FaceDetectorOptions(base_options=base_options)
    return vision.FaceDetector.create_from_options(options)


def load_model(device: torch.device) -> EmotionRecognitionNet:
    model = EmotionRecognitionNet()
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    logger.info("Loaded %s (validation accuracy: %.2f%%)", MODEL_PATH.name, checkpoint["accuracy"])
    return model


def detect_face_box(detector: vision.FaceDetector, frame_bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = detector.detect(mp_image)
    if not result.detections:
        return None

    detection = result.detections[0]
    bbox = detection.bounding_box
    height, width = frame_bgr.shape[:2]
    x = max(bbox.origin_x, 0)
    y = max(bbox.origin_y, 0)
    w = min(bbox.width, width - x)
    h = min(bbox.height, height - y)
    if w <= 0 or h <= 0:
        return None
    return x, y, w, h


def preprocess_face(frame_bgr: np.ndarray, box: tuple[int, int, int, int], transform) -> torch.Tensor:
    x, y, w, h = box
    face_bgr = frame_bgr[y : y + h, x : x + w]
    face_gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    tensor = transform(face_gray)
    return tensor.unsqueeze(0)


def main() -> None:
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    model = load_model(device)
    face_detector = build_face_detector()

    transform = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((48, 48)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    capture = open_capture(args.source)
    if not capture.isOpened():
        logger.error("Could not open video source: %s", args.source)
        return

    robot_scene.connect(gui=True)

    is_file_source = args.source != "webcam"
    recent_predictions: collections.deque[int] = collections.deque(maxlen=STABILIZATION_WINDOW)
    stable_emotion_index: int | None = None
    stable_confidence = 0.0
    held_emotion_index: int | None = None
    next_due_time = 0.0
    gesture_played_for_hold = False

    window_name = "EmoRobot"
    logger.info("Press 'q' to quit")

    try:
        while True:
            ret, frame = capture.read()
            if not ret:
                if is_file_source:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                logger.warning("Failed to read frame, stopping")
                break

            box = detect_face_box(face_detector, frame)
            if box is not None:
                x, y, w, h = box
                with torch.no_grad():
                    tensor = preprocess_face(frame, box, transform).to(device)
                    outputs = model(tensor)
                    probabilities = F.softmax(outputs, dim=1)
                    confidence, predicted_index = torch.max(probabilities, dim=1)

                recent_predictions.append(predicted_index.item())
                if len(recent_predictions) == STABILIZATION_WINDOW:
                    counts = collections.Counter(recent_predictions)
                    majority_index, majority_count = counts.most_common(1)[0]
                    if majority_count >= STABLE_VOTE_THRESHOLD:
                        stable_emotion_index = majority_index
                        stable_confidence = confidence.item()

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                if stable_emotion_index is not None:
                    label = f"{EMOTIONS[stable_emotion_index]} ({stable_confidence:.2f})"
                    cv2.putText(
                        frame, label, (x, max(y - 10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
                    )

            now = time.time()
            if stable_emotion_index is not None and stable_emotion_index != held_emotion_index:
                held_emotion_index = stable_emotion_index
                next_due_time = now + EMOTION_HOLD_SECONDS
                gesture_played_for_hold = False
            elif stable_emotion_index is not None and now >= next_due_time:
                emotion_name = EMOTIONS[stable_emotion_index]
                voice.say(emotion_name)
                if not gesture_played_for_hold:
                    robot_scene.play_gesture(emotion_name)
                    gesture_played_for_hold = True
                next_due_time = now + EMOTION_HOLD_SECONDS

            robot_scene.step()
            if not robot_scene.is_connected():
                logger.warning("PyBullet window was closed, stopping")
                break
            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        robot_scene.disconnect()


if __name__ == "__main__":
    main()
