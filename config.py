"""UzSL real vaqt tarjima tizimi - umumiy sozlamalar."""
from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"          # data/<jest_nomi>/<n>.npy
MODEL_PATH = ROOT / "uzsl_stgcn.pt"

# --- Jestlar lug'ati (maqolada 50 ta; bu yerda namuna sifatida, o'zingiznikiga almashtiring) ---
CLASSES = [
    "Salom", "Rahmat", "Iltimos", "Xayr", "Ha", "Yo'q",
    "Yordam", "Kechirasiz", "Yaxshi", "Yomon",
    # ... 50 tagacha davom ettiring
]
NUM_CLASSES = len(CLASSES)

# --- Ketma-ketlik parametrlari ---
T = 30                  # bitta jest uchun kadrlar soni (~1 soniya, 30 FPS)
NUM_HAND = 21           # har qo'lda 21 nuqta
POSE_IDS = [11, 12, 13, 14, 15, 16]   # yelkalar, tirsaklar, bilaklar (MediaPipe Pose)
NUM_NODES = 2 * NUM_HAND + len(POSE_IDS)   # 42 + 6 = 48 tugun
IN_CHANNELS = 3         # (x, y, z)

# --- O'qitish ---
BATCH_SIZE = 32
EPOCHS = 80
LR = 1e-3
WEIGHT_DECAY = 1e-4
TEST_SPLIT = 0.2
SEED = 42

# --- Real vaqt ---
CONF_THRESHOLD = 0.85   # maqoladagi ishonch chegarasi
COOLDOWN_SEC = 2.0      # takrorlanishni bostirish
TTS_VOICE = "uz-UZ-MadinaNeural"
