"""Real vaqt rejimida UzSL -> matn + ovoz.  Ishga tushirish: python realtime.py"""
import time
from collections import deque
import cv2
import numpy as np
import torch
from config import *
from landmarks import make_holistic, process, extract_frame, draw
from model import STGCN
from tts import Speaker
from ui import put_text

INFER_EVERY = 3        # har 3 kadrda bir marta bashorat (CPU yukini kamaytirish)
MIN_VISIBLE = 0.5      # oynadagi kadrlarning kamida shu ulushida qo'l ko'rinishi kerak
CONFIRM = 2            # ketma-ket shuncha bashorat bir xil bo'lsa tasdiqlanadi


def main():
    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    classes = ckpt["classes"]
    model = STGCN(num_classes=len(classes)); model.load_state_dict(ckpt["model"]); model.eval()

    speaker = Speaker()
    buf = deque(maxlen=T)
    sentence, last_word, last_time, streak, cand = [], None, 0.0, 0, None
    fps_t, fps = time.time(), 0.0
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    idx, info = 0, ""

    with make_holistic() as hol:
        while cap.isOpened():
            ok, img = cap.read()
            if not ok:
                break
            img = cv2.flip(img, 1)
            res = process(hol, img)
            draw(img, res)
            buf.append(extract_frame(res))
            idx += 1

            if len(buf) == T and idx % INFER_EVERY == 0:
                seq = np.stack(buf)
                visible = np.mean(np.abs(seq[:, :2 * NUM_HAND]).sum((1, 2)) > 0)
                if visible >= MIN_VISIBLE:
                    x = torch.from_numpy(seq).permute(2, 0, 1).unsqueeze(0).float()
                    with torch.no_grad():
                        p = torch.softmax(model(x), 1)[0]
                    conf, c = p.max(0)
                    conf, c = conf.item(), c.item()
                    info = f"{classes[c]} ({conf*100:.0f}%)"
                    # ishonch chegarasi + takrorlanishni bostirish buferi
                    streak = streak + 1 if (c == cand and conf > CONF_THRESHOLD) else (1 if conf > CONF_THRESHOLD else 0)
                    cand = c if conf > CONF_THRESHOLD else None
                    now = time.time()
                    if streak >= CONFIRM and (c != last_word or now - last_time > COOLDOWN_SEC):
                        word = classes[c]
                        sentence.append(word); sentence = sentence[-8:]
                        speaker.say(word)
                        last_word, last_time, streak = c, now, 0
                else:
                    info = "Qo'l ko'rinmayapti"

            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - fps_t, 1e-6); fps_t = now
            img = put_text(img, f"FPS: {fps:.0f}   {info}", (10, 10), 22)
            img = put_text(img, " ".join(sentence) or "...", (10, img.shape[0] - 50), 30,
                           color=(0, 255, 120))
            cv2.imshow("UzSL -> Matn va Ovoz", img)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("c"):
                sentence.clear()
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
