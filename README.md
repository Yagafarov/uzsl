# UzSL -> Matn va Ovoz (MediaPipe + ST-GCN)

Maqoladagi tizimning ishlaydigan dasturi.

## O'rnatish
    python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
    pip install -r requirements.txt

## Ishlatish
1. `config.py` dagi `CLASSES` ro'yxatiga jestlarni yozing (maqolada 50 ta).
2. `python collect_data.py`  - har bir jest uchun ~120 namuna yozing (turli yorug'lik/fon).
3. `python train.py`         - 80/20 bo'lib o'qitadi, eng yaxshi model `uzsl_stgcn.pt` ga saqlanadi.
4. `python realtime.py`      - real vaqt tarjima (q - chiqish, c - gapni tozalash).

## Tuzilma
- landmarks.py - MediaPipe Holistic: 2x21 qo'l + 6 tana nuqtasi (48 tugun, x/y/z), normalizatsiya
- graph.py     - skelet grafi, 3 qismli fazoviy bo'lish
- model.py     - 6 blokli ST-GCN (fazoviy GCN + vaqtinchalik konv. + BN + ReLU), GAP, Softmax
- realtime.py  - ishonch chegarasi 0.85 + takrorlanishni bostirish + TTS
- tts.py       - edge-tts (uz-UZ) neyron ovoz, internet kerak; zaxira: pyttsx3
