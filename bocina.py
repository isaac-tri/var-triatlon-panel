"""Detector de bocina en audio (para marcar la salida automáticamente).

Bocina = sonido FUERTE (>= +15 dB sobre el ruido de fondo), TONAL (energía concentrada en picos,
no ruido de público/agua/viento) y SOSTENIDO (>= 0,15 s). Devuelve el instante en que EMPIEZA.

Uso suelto para probar con un fichero:  python bocina.py audio.wav
"""
import sys
import numpy as np

SR = 16000
VENTANA = 512            # 32 ms
PASO = 320               # 20 ms
SOBRE_FONDO_DB = 15      # cuánto más fuerte que el ruido de fondo
TONALIDAD_MIN = 17       # pico espectral / media en 300–3000 Hz (bocina ~20; voz ≤15; ruido ~3)
DURACION_MIN = 0.15      # s
FMIN, FMAX = 300, 3000


class DetectorBocina:
    def __init__(self, sr=SR):
        self.sr = sr
        self.f = np.fft.rfftfreq(VENTANA, 1 / sr)
        self.banda = (self.f >= FMIN) & (self.f <= FMAX)
        self.hann = np.hanning(VENTANA)
        self.buf = np.zeros(0, np.float32)
        self.fondo_db = None
        self.racha = 0
        self.inicio = None        # muestra en que empezó la racha
        self.n = 0                # muestras consumidas
        self.ultimo = {"db": -99.0, "tono": 0.0, "fondo": -99.0}
        self.disparada = False

    def rearmar(self):
        self.racha, self.inicio, self.disparada = 0, None, False

    def alimentar(self, muestras):
        """Mete audio (float32 -1..1). Devuelve el segundo (en muestras/sr desde el inicio) en que empezó
        la bocina si se acaba de confirmar; si no, None."""
        self.buf = np.concatenate([self.buf, muestras])
        res = None
        while len(self.buf) >= VENTANA:
            v = self.buf[:VENTANA]
            self.buf = self.buf[PASO:]
            ini = self.n
            self.n += PASO
            db = 20 * np.log10(np.sqrt(np.mean(v ** 2)) + 1e-9)
            S = np.abs(np.fft.rfft(v * self.hann))[self.banda]
            tono = float(S.max() / (S.mean() + 1e-9))
            if self.fondo_db is None:
                self.fondo_db = db
            fuerte = db > self.fondo_db + SOBRE_FONDO_DB
            if not fuerte:  # el fondo solo se actualiza con lo que no es bocina (media lenta)
                self.fondo_db = 0.98 * self.fondo_db + 0.02 * db
            self.ultimo = {"db": round(float(db), 1), "tono": round(float(tono), 1), "fondo": round(float(self.fondo_db), 1)}
            if fuerte and tono >= TONALIDAD_MIN:
                if self.racha == 0:
                    self.inicio = ini
                self.racha += 1
                if not self.disparada and self.racha * PASO / self.sr >= DURACION_MIN:
                    self.disparada = True
                    res = self.inicio / self.sr
            else:
                self.racha = 0
        return res


if __name__ == "__main__":
    import wave
    w = wave.open(sys.argv[1]); assert w.getframerate() == SR and w.getnchannels() == 1
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    d = DetectorBocina()
    for k in range(0, len(x), 1600):
        t = d.alimentar(x[k:k + 1600])
        if t is not None:
            print(f"BOCINA en {t:.2f} s")
