"""MediaPipe Holistic orqali 3D skelet nuqtalarini ajratish va normalizatsiya."""
import numpy as np
import cv2
import mediapipe as mp
from config import NUM_HAND, POSE_IDS, NUM_NODES

mp_holistic = mp.solutions.holistic
mp_draw = mp.solutions.drawing_utils


def make_holistic():
    return mp_holistic.Holistic(
        static_image_mode=False, model_complexity=1,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)


def _hand_array(lms):
    if lms is None:
        return np.zeros((NUM_HAND, 3), np.float32), False
    return np.array([[p.x, p.y, p.z] for p in lms.landmark], np.float32), True


def _norm_hand(h):
    """Bilak (0-nuqta) koordinata boshi, kaft o'lchamiga (0->9 masofa) masshtablash."""
    h = h - h[0]
    scale = np.linalg.norm(h[9]) + 1e-6
    return h / scale


def extract_frame(results):
    """Bitta kadr uchun (NUM_NODES, 3) massiv. Topilmagan qo'l = nollar."""
    lh, okl = _hand_array(results.left_hand_landmarks)
    rh, okr = _hand_array(results.right_hand_landmarks)
    if okl: lh = _norm_hand(lh)
    if okr: rh = _norm_hand(rh)

    if results.pose_landmarks:
        pose = np.array([[results.pose_landmarks.landmark[i].x,
                          results.pose_landmarks.landmark[i].y,
                          results.pose_landmarks.landmark[i].z] for i in POSE_IDS], np.float32)
        # tanani yelkalar markaziga nisbatan va yelka kengligiga masshtablash
        center = (pose[0] + pose[1]) / 2
        width = np.linalg.norm(pose[0] - pose[1]) + 1e-6
        pose = (pose - center) / width
    else:
        pose = np.zeros((len(POSE_IDS), 3), np.float32)

    frame = np.concatenate([lh, rh, pose], axis=0)
    assert frame.shape == (NUM_NODES, 3)
    return frame


def draw(image, results):
    mp_draw.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
    mp_draw.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
    mp_draw.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)


def process(holistic, bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    return holistic.process(rgb)
