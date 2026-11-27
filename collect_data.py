"""Veb-kameradan UzSL jestlarini yozib olish.

Ishlatish:  python collect_data.py
  - raqam tugmalari (0-9) yoki [ ] bilan jest tanlanadi
  - SPACE: 3 soniya sanash, so'ng T kadrli namuna yoziladi
  - q: chiqish
Namunalar data/<Jest>/<n>.npy ko'rinishida (T, V, 3) saqlanadi.
"""
import time
import cv2
import numpy as np
from config import CLASSES, DATA_DIR, T
from landmarks import make_holistic, process, extract_frame, draw
from ui import put_text


def main():
    cap = cv2.VideoCapture(0)
    cur = 0
    with make_holistic() as hol:
        recording, buf, countdown_until = False, [], 0
        while cap.isOpened():
            ok, img = cap.read()
            if not ok:
                break
            img = cv2.flip(img, 1)
            res = process(hol, img)
            draw(img, res)
            name = CLASSES[cur]
            folder = DATA_DIR / name
            n_have = len(list(folder.glob("*.npy"))) if folder.exists() else 0

            now = time.time()
            status = f"[{cur}] {name}  (namunalar: {n_have})"
            if now < countdown_until:
                status += f"  Tayyorlaning: {countdown_until - now:.1f}"
            elif recording:
                buf.append(extract_frame(res))
                status += f"  YOZILMOQDA {len(buf)}/{T}"
                if len(buf) == T:
                    folder.mkdir(parents=True, exist_ok=True)
                    np.save(folder / f"{n_have}.npy", np.stack(buf).astype(np.float32))
                    recording, buf = False, []
            img = put_text(img, status, (10, 10), 26)
            img = put_text(img, "SPACE: yozish | [ ]: jest almashtirish | q: chiqish", (10, 45), 20)
            cv2.imshow("UzSL - ma'lumot yig'ish", img)

            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            elif k == ord("]"):
                cur = (cur + 1) % len(CLASSES)
            elif k == ord("["):
                cur = (cur - 1) % len(CLASSES)
            elif k == 32 and not recording and now >= countdown_until:
                countdown_until = now + 3.0
                recording = True
                buf = []
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
