"""O'zbekcha Text-to-Speech: edge-tts (neyron) + pyttsx3 (zaxira). Fonda ishlaydi."""
import asyncio, tempfile, threading, queue, os
from config import TTS_VOICE


class Speaker:
    def __init__(self):
        self.q = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

    def say(self, text):
        self.q.put(text)

    def _worker(self):
        while True:
            text = self.q.get()
            try:
                self._speak_edge(text)
            except Exception as e:
                print("edge-tts ishlamadi, zaxira TTS:", e)
                self._speak_fallback(text)

    @staticmethod
    def _speak_edge(text):
        import edge_tts, pygame
        path = os.path.join(tempfile.gettempdir(), "uzsl_tts.mp3")
        asyncio.run(edge_tts.Communicate(text, TTS_VOICE).save(path))
        if not pygame.mixer.get_init():
            pygame.mixer.init()
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.wait(50)
        pygame.mixer.music.unload()

    @staticmethod
    def _speak_fallback(text):
        try:
            import pyttsx3
            e = pyttsx3.init(); e.say(text); e.runAndWait()
        except Exception as e:
            print("TTS mavjud emas:", e)
