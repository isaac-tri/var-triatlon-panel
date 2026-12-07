"""Vídeo en directo de las webcams de Alicante (Comunitat Valenciana) con detección + seguimiento.

Modelos a elegir desde el panel (?modelo=): YOLO11 s/m/l (BoT-SORT con ReID) o RF-DETR M (ByteTrack).

ffmpeg (sistema) lee el HLS -> YOLO detecta y sigue (ByteTrack) -> vídeo anotado en MJPEG.
Panel en http://localhost:8091  (cambiar cámara: botones o /?cam=AlicanteExplanada)

Uso: python live_video.py
"""
import collections, json, re, shutil, subprocess, threading, time, unicodedata
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs

# ffmpeg del sistema (Homebrew) si está; si no, el estático de imageio-ffmpeg del entorno
try:
    FFMPEG = shutil.which("ffmpeg") or __import__("imageio_ffmpeg").get_ffmpeg_exe()
except Exception:
    FFMPEG = "ffmpeg"

import cv2
import numpy as np
from ultralytics import YOLO

CAMARAS = {
    "AlicantePuerto": "Puerto – Plaza del Puerto",
    "AlicanteExplanada": "Explanada de España",
    "AlicanteCentro": "Plaza del Ayuntamiento",
    "ElCampello": "El Campello – playa (hacia San Juan)",
    "iPhone": "iPhone (en directo)",
}
URL = "https://streaming.comunitatvalenciana.com/webcam/{}/manifest.m3u8"
W, H, FPS = 1280, 720, 10
CLASES = {0: "persona", 1: "bici", 2: "coche", 3: "moto", 5: "autobús", 7: "camión"}
# umbral mínimo por clase: personas bajo (salen pequeñas); camión/autobús alto (toldos y fachadas confunden)
UMBRAL = {0: 0.15, 1: 0.3, 2: 0.3, 3: 0.3, 5: 0.5, 7: 0.5}
COLOR = {0: (255, 200, 0), 1: (0, 200, 255), 2: (0, 220, 0), 3: (255, 0, 200), 5: (0, 140, 255), 7: (0, 0, 255)}
BASE = Path(__file__).parent
MODELOS = {
    "yolo11s": "YOLO11s (rápido)",
    "yolo11m": "YOLO11m",
    "yolo11l": "YOLO11l (preciso)",
    "rfdetr": "RF-DETR M (transformer)",
    "salidas": "Salidas (pontón)",
    "montaje": "Línea montaje/desmontaje",
    "todo": "YOLO11s · 80 clases",
    "yoloe": "YOLOE · objetos automáticos (4.585 clases)",
}
GENERICOS = {"todo", "yoloe"}   # modos que detectan cualquier objeto: la clase viene como texto
ES = json.load(open(BASE / "modelos" / "clases_es.json", encoding="utf-8"))  # inglés -> castellano (opus-mt + correcciones)
RUTA_YOLO = {"yolo11s": "yolo11s.pt",
             "yolo11m": BASE / "modelos" / "yolo11m.pt", "yolo11l": BASE / "modelos" / "yolo11l.pt"}
RF_A_COCO = {1: 0, 2: 1, 3: 2, 4: 3, 6: 5, 8: 7}   # ids de RF-DETR (COCO 1..90) -> ids de YOLO


class Estado:
    def __init__(self):
        self.lock = threading.Lock()
        self.cam = "AlicantePuerto"
        self.modelo = "yolo11s"
        self.gen_mod = 0            # sube al cambiar de modelo (no reconecta la cámara)
        self.agua = "derecha"       # modo salidas: lado de la imagen hacia el que saltan
        self.orden = None           # modo salidas: "bocina" / "rearmar" pendiente
        self.bocina_t = None        # instante (reloj) en que empezó la bocina
        self.bocina_auto = True     # detectar la bocina con el micrófono del iPhone
        self.audio = {}             # medidor: dB, tonalidad, fondo
        self.ultimo_t = None        # instante en que se capturó el último fotograma
        self.proc = None            # ffmpeg de la cámara activa (para cortarlo si se cuelga o se cambia)
        self.gen_bocina = 0         # sube al rearmar (el oído vuelve a escuchar)
        self.regla = "desmontaje"   # modo línea: "desmontaje" (T2) o "montaje" (T1)
        self.linea_manual = None    # modo línea: (x1, y1, x2, y2) marcada con dos clics; None = automática
        self.ultimo = None          # último fotograma crudo
        self.jpg = None             # último fotograma anotado (JPEG)
        self.stats = {}
        self.gen = 0                # sube al cambiar de cámara


E = Estado()


def indice_iphone(audio=False):
    """Índice AVFoundation de la cámara (o del micrófono) del iPhone por Continuity; None si no está."""
    txt = subprocess.run([FFMPEG, "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                         capture_output=True, text=True).stderr
    partes = txt.split("audio devices")
    zona = partes[1] if audio else partes[0]
    for i, nombre in re.findall(r"\[(\d+)\] (.+)", zona):
        if "iPhone" in nombre and "cenital" not in nombre.lower() and "desk" not in nombre.lower():
            return i
    return None


def vigilante():
    """Si la cámara deja de mandar fotogramas 5 s (iPhone desconectado, stream caído), corta ffmpeg para reintentar."""
    while True:
        time.sleep(1)
        p, ult = E.proc, E.ultimo_t
        if p is not None and p.poll() is None and ult is not None and time.time() - ult > 5:
            p.kill()


def oido():
    """Escucha el micrófono del iPhone en modo salidas y marca la bocina en cuanto se confirma."""
    from bocina import DetectorBocina, SR
    while True:
        if not (E.cam == "iPhone" and E.modelo == "salidas" and E.bocina_auto):
            E.audio = {}; time.sleep(0.5); continue
        idx = indice_iphone(audio=True)
        if idx is None:
            time.sleep(3); continue
        p = subprocess.Popen([FFMPEG, "-v", "error", "-nostdin", "-f", "avfoundation", "-i", f":{idx}",
                              "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        det, gen = DetectorBocina(), E.gen_bocina
        try:
            while E.cam == "iPhone" and E.modelo == "salidas" and E.bocina_auto:
                raw = p.stdout.read(1600 * 2)          # 0,1 s
                if not raw:
                    break
                ahora = time.time()
                if E.gen_bocina != gen:                # rearmar: vuelve a escuchar
                    det.rearmar(); gen = E.gen_bocina
                t0 = det.alimentar(np.frombuffer(raw, np.int16).astype(np.float32) / 32768)
                E.audio = dict(det.ultimo, auto=True)
                if t0 is not None:
                    inicio = ahora - (det.n - t0 * SR) / SR   # instante real en que empezó a sonar
                    with E.lock:
                        E.bocina_t, E.orden = inicio, "bocina"
        finally:
            p.kill()


def lector():
    """Mantiene ffmpeg leyendo la cámara activa y guarda siempre el fotograma más reciente."""
    while True:
        gen, cam = E.gen, E.cam
        # el servidor entrega bloques de 10 s: -re los reproduce a ritmo real en vez de a ráfagas;
        # -live_start_index -1 empieza por el último bloque (≈10–20 s de retraso respecto al directo)
        if cam == "iPhone":  # cámara del iPhone por Continuity Camera (mismo Apple ID, cerca y con Wi-Fi/Bluetooth)
            idx = indice_iphone()
            if idx is None:
                time.sleep(3); continue
            entrada = ["-f", "avfoundation", "-framerate", "30", "-i", f"{idx}:none"]
        else:
            entrada = ["-re", "-live_start_index", "-1", "-i", URL.format(cam)]
        cmd = [FFMPEG, "-v", "error", "-nostdin", *entrada,
               "-vf", f"fps={FPS},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=W * H * 3)
        E.proc, E.ultimo_t = p, time.time()
        try:
            while E.gen == gen:
                buf = p.stdout.read(W * H * 3)
                if len(buf) < W * H * 3:
                    break
                with E.lock:
                    E.ultimo = np.frombuffer(buf, np.uint8).reshape(H, W, 3); E.ultimo_t = time.time()
        finally:
            p.kill()
        if E.gen == gen:
            time.sleep(2)  # se cortó el stream: reintentar


class Detector:
    """Envuelve YOLO o RF-DETR con la misma salida: [(caja, clase_yolo, id, conf)]."""

    def __init__(self, clave):
        self.clave = clave
        if clave == "rfdetr":
            from rfdetr import RFDETRMedium
            from trackers import ByteTrackTracker
            self.m = RFDETRMedium()
            self.trk = ByteTrackTracker(frame_rate=FPS, track_activation_threshold=0.15)
        elif clave == "yoloe":
            from ultralytics import YOLOE
            self.m = YOLOE(str(BASE / "modelos" / "yoloe-11s-seg-pf.pt"))   # sin indicaciones: vocabulario LVIS
        elif clave == "todo":
            self.m = YOLO(str(RUTA_YOLO["yolo11s"]))
        else:
            self.m = YOLO(str(RUTA_YOLO[clave]))

    def __call__(self, f, persist):
        if self.clave in GENERICOS:
            r = self.m.track(f, persist=persist, conf=0.25, imgsz=960, device="mps", verbose=False)[0]
            if r.boxes is None or r.boxes.id is None:
                return []
            return [(tuple(b), ES.get(r.names[c], r.names[c]), i, cf) for b, c, i, cf in zip(
                map(tuple, r.boxes.xyxy.int().tolist()), r.boxes.cls.int().tolist(),
                r.boxes.id.int().tolist(), r.boxes.conf.tolist())]
        if self.clave == "rfdetr":
            from PIL import Image
            if not persist:
                self.trk.reset()
            d = self.m.predict(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), threshold=0.15)
            d = d[np.isin(d.class_id, list(RF_A_COCO))]
            d = self.trk.update(d)
            d = d[d.tracker_id >= 0]
            return [(tuple(map(int, b)), RF_A_COCO[int(c)], int(i), float(cf))
                    for b, c, i, cf in zip(d.xyxy, d.class_id, d.tracker_id, d.confidence)]
        r = self.m.track(f, persist=persist, classes=list(CLASES), conf=0.15, imgsz=1280,
                         device="mps", tracker=str(BASE / "botsort_reid.yaml"), verbose=False)[0]
        if r.boxes is None or r.boxes.id is None:
            return []
        return list(zip(map(tuple, r.boxes.xyxy.int().tolist()), r.boxes.cls.int().tolist(),
                        r.boxes.id.int().tolist(), r.boxes.conf.tolist()))


def nuevo_modelo(clave):
    if clave == "montaje":
        from montaje import Linea
        t = Linea(regla=E.regla, imgsz=960); t.clave = "montaje"
        return t
    if clave == "salidas":
        from salidas import Salidas
        t = Salidas(agua=E.agua); t.clave = "salidas"
        return t
    if clave == "casco":
        from casco import Transicion
        t = Transicion(); t.clave = "casco"
        return t
    return Detector(clave)


def detector():
    modelo = nuevo_modelo(E.modelo)
    estelas = collections.defaultdict(lambda: collections.deque(maxlen=25))
    vistos = collections.defaultdict(set)   # clase -> IDs únicos vistos en esta cámara
    gen_actual, t_fps, n_fps, fps_real = (-1, -1), time.time(), 0, 0.0
    while True:
        with E.lock:
            f = E.ultimo; E.ultimo = None; t_cap = E.ultimo_t
        if f is None:
            time.sleep(0.01); continue
        if (E.gen, E.gen_mod) != gen_actual:  # cámara o modelo nuevo: reiniciar seguimiento y contadores
            gen_actual = (E.gen, E.gen_mod); estelas.clear(); vistos.clear(); persist = False
            if modelo.clave != E.modelo:
                modelo = nuevo_modelo(E.modelo)
            elif modelo.clave in ("casco", "salidas", "montaje"):
                modelo.reiniciar()
        else:
            persist = True
        t_det = time.time()
        extra = {}
        if modelo.clave == "montaje":
            with E.lock:
                orden, E.orden = E.orden, None
            if orden == "rearmar" or modelo.regla != E.regla:
                modelo.reiniciar(); modelo.regla = E.regla
            modelo.manual = E.linea_manual
            img, extra = modelo.procesar(f, t_cap)
            extra = dict(extra, regla=E.regla, manual=E.linea_manual is not None)
            ms = (time.time() - t_det) * 1000
            ahora = collections.Counter({"persona": len(modelo.estado)})
            vistos.clear()
            vistos.update({"cruces": set(modelo.veredicto),
                           "infracciones": {k for k, v in modelo.veredicto.items() if v[0] == "INFRACCION"}})
            dets = []
        elif modelo.clave == "salidas":
            with E.lock:
                orden, E.orden = E.orden, None
            if orden == "rearmar":
                modelo.reiniciar()
            elif orden == "bocina":
                modelo.marcar_bocina(E.bocina_t or t_cap)
            modelo.agua = E.agua
            img, extra = modelo.procesar(f, t_cap)         # tiempo de captura, no de proceso
            extra = dict(extra, audio=E.audio, auto=E.bocina_auto)
            ms = (time.time() - t_det) * 1000
            ahora = collections.Counter({"persona": len(modelo.base)})
            vistos.clear()
            vistos.update({"arrancadas": set(modelo.arranque), "salidas nulas": set(modelo.avisos)})
            dets = []
        elif modelo.clave == "casco":
            img, info = modelo.procesar(f, t_det)
            ms = (time.time() - t_det) * 1000
            ahora = collections.Counter({"persona": len(modelo.casco)})
            vistos.clear()
            vistos.update({"cascos quitados": set(modelo.t_casco_fuera), "bicis dejadas": set(modelo.t_bici_dejada),
                           "infracciones": set(modelo.infracciones)})
            dets = []
        else:
            dets = modelo(f, persist)
            ms = (time.time() - t_det) * 1000
            img = f.copy()
            ahora = collections.Counter()
        if True:
            for (x1, y1, x2, y2), c, tid, cf in dets:
                if isinstance(c, str):  # modo genérico: cualquier objeto, color estable por nombre
                    nombre = c
                    col = tuple(int(v) for v in np.random.default_rng(abs(hash(c)) % 2**32).integers(60, 255, 3))
                else:
                    if cf < UMBRAL[c]:
                        continue
                    if c == 0 and y2 - y1 > 0.35 * H:  # «persona» enorme = figura/estatua (las reales miden < 170 px)
                        continue
                    nombre, col = CLASES[c], COLOR[c]
                ahora[nombre] += 1; vistos[nombre].add(tid)
                cx, cy = (x1 + x2) // 2, y2
                estelas[tid].append((cx, cy))
                pts = np.array(estelas[tid], np.int32)
                if len(pts) > 1:
                    cv2.polylines(img, [pts], False, col, 2)
                cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
                rotulo = unicodedata.normalize("NFKD", nombre).encode("ascii", "ignore").decode()  # OpenCV no pinta tildes
                cv2.putText(img, f"{rotulo} {tid}", (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        n_fps += 1
        if time.time() - t_fps >= 2:
            fps_real = n_fps / (time.time() - t_fps); t_fps, n_fps = time.time(), 0
        cv2.putText(img, f"{CAMARAS[E.cam]}  |  {MODELOS[modelo.clave]}  |  {fps_real:.1f} fps  {ms:.0f} ms", (12, H - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with E.lock:
            E.jpg = jpg.tobytes()
            E.stats = {"cam": E.cam, "nombre": CAMARAS[E.cam], "fps": round(fps_real, 1), "ms": round(ms),
                       "modelo": modelo.clave, "generico": modelo.clave in GENERICOS, "salidas": extra, "linea": extra,
                       "ahora": dict(ahora), "unicos": {k: len(v) for k, v in vistos.items()}}


_f = Path(__file__).parent / ".panel_clave"
CLAVE = _f.read_text().strip() if _f.exists() else ""


class H_(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        # Por el túnel de Cloudflare (cabecera Cf-Connecting-IP) se pide usuario/contraseña; en local, no
        if CLAVE and self.headers.get("Cf-Connecting-IP"):
            import base64
            if self.headers.get("Authorization") != "Basic " + base64.b64encode(f"var:{CLAVE}".encode()).decode():
                self.send_response(401); self.send_header("WWW-Authenticate", 'Basic realm="VAR triatlon"')
                self.end_headers(); return
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path == "/":
            cam = q.get("cam", [None])[0]
            if cam in CAMARAS and cam != E.cam:
                E.cam = cam; E.gen += 1
                if E.proc is not None:
                    E.proc.kill()                   # no esperar a que la cámara anterior mande otro fotograma
            mod = q.get("modelo", [None])[0]
            if mod in MODELOS and mod != E.modelo:
                E.modelo = mod; E.gen_mod += 1
            body = (BASE / "web" / "video.html").read_bytes()
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        elif u.path in ("/regla", "/linea", "/linea_auto"):
            with E.lock:
                if u.path == "/regla":
                    E.regla = "montaje" if E.regla == "desmontaje" else "desmontaje"
                elif u.path == "/linea":
                    E.linea_manual = tuple(float(q[k][0]) for k in ("x1", "y1", "x2", "y2"))
                else:
                    E.linea_manual = None
                E.orden = "rearmar"
            self.send_response(204); self.end_headers()
        elif u.path in ("/bocina", "/rearmar", "/agua", "/bocina_auto"):
            with E.lock:
                if u.path == "/agua":
                    E.agua = "izquierda" if E.agua == "derecha" else "derecha"
                elif u.path == "/bocina_auto":
                    E.bocina_auto = not E.bocina_auto
                elif u.path == "/bocina":           # manual: ahora mismo
                    E.bocina_t, E.orden = time.time(), "bocina"
                else:                               # rearmar
                    E.orden, E.bocina_t = "rearmar", None; E.gen_bocina += 1
            self.send_response(204); self.end_headers()
        elif u.path == "/stats":
            with E.lock:
                body = json.dumps(dict(E.stats, camaras=CAMARAS, modelos=MODELOS, modelo_pedido=E.modelo),
                                  ensure_ascii=False).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)
        elif u.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store"); self.end_headers()
            ultimo = None
            try:
                while True:
                    with E.lock:
                        jpg = E.jpg
                    if jpg is not None and jpg is not ultimo:
                        ultimo = jpg
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_response(404); self.end_headers()


if __name__ == "__main__":
    threading.Thread(target=lector, daemon=True).start()
    threading.Thread(target=detector, daemon=True).start()
    threading.Thread(target=oido, daemon=True).start()
    threading.Thread(target=vigilante, daemon=True).start()
    print("Vídeo en directo en http://localhost:8091", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8091), H_).serve_forever()
