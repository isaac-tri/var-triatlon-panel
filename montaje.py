"""Veredicto en la línea de montaje (T1) y desmontaje (T2).

  - LÍNEA: se detecta sola (franja roja/magenta, larga y fina) y se sigue en el tiempo descontando el
    movimiento de la cámara; si no se ve, se mantiene la última posición hasta 2 s. También se puede fijar a mano.
  - MONTADA / A PIE: con la bici asociada (YOLO11 "bicycle"), montada = los dos tobillos claramente por
    encima del suelo de la rueda (en los pedales); a pie = algún tobillo a la altura del suelo.
  - CRUCE: la rueda/pies pasan de un lado de la línea al otro.
  - REGLA desmontaje (T2): cruzar la línea MONTADA = INFRACCIÓN; cruzar a pie = LEGAL.
    REGLA montaje (T1): montarse ANTES de cruzar la línea = INFRACCIÓN; montarse después = LEGAL.

Uso: python montaje.py pruebas/paris2024/t2.mp4 --desde 174 --hasta 186 --regla desmontaje
"""
import argparse, collections, json
from pathlib import Path

import cv2, numpy as np
from ultralytics import YOLO

BASE = Path(__file__).parent
TOBILLOS = [15, 16]
HOMBROS, CADERAS = [5, 6], [11, 12]
INCLINACION_BICI = 25      # grados: montada vas inclinada sobre el manillar; andando, erguida
VERDE, ROJO, GRIS, NARANJA = (0, 200, 0), (0, 0, 230), (170, 170, 170), (0, 140, 255)


def dist(p, l):
    """Distancia con signo (px) del punto p a la recta l=(x1,y1,x2,y2)."""
    x1, y1, x2, y2 = l
    return ((x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1)) / (np.hypot(x2 - x1, y2 - y1) + 1e-6)


class Linea:
    def __init__(self, regla="desmontaje", pose="yolo11s-pose", device="mps", imgsz=1280, color="auto"):
        from salidas import ruta_pose
        self.pose = YOLO(str(ruta_pose(pose)))
        self.det = YOLO("yolo11s.pt")
        self.regla, self.device, self.imgsz = regla, device, imgsz
        self.color = color                                 # "rojo" (desmontaje en París), "verde" (montaje), "auto"
        self.manual = None
        self.reiniciar()

    def reiniciar(self):
        self.linea, self.t_linea = None, -1e9
        self.prev_g, self.prev_h = None, None
        self.plano, self.persist = 0, False
        self.salto_linea = False
        self.lejos = 0                                     # fotogramas seguidos con línea detectada lejos de la predicción
        self.buena = None                                  # última línea detectada de verdad (en este plano)
        self.reiniciar_plano()
        self.veredicto = {}                                # bici -> ("LEGAL"/"INFRACCION"/"REVISAR", motivo, t)

    def reiniciar_plano(self):
        self.llegada = None                                # lado de la línea por el que llegan (por plano)
        self.d_inicio = []                                 # distancias de las bicis al empezar el plano
        self.lado_ult = {}                                 # bici -> último lado visto
        self.visto = {}                                    # bici -> (t, punto, d, alto)
        self.relevo = []                                   # bicis perdidas junto a la línea, lado de llegada
        self.estados = collections.defaultdict(lambda: collections.deque(maxlen=8))   # bici -> montada/a pie
        self.estado = {}
        self.pendiente = {}                                # bici -> t del cruce por relevo (se decide con sus 3 primeros estados)

    # ---------- línea ----------
    def detectar_linea(self, f, minimo=0.12):
        H, W = f.shape[:2]
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        m = np.zeros(hsv.shape[:2], np.uint8)
        if self.color in ("rojo", "auto"):
            m |= cv2.inRange(hsv, (155, 85, 110), (180, 255, 255)) | cv2.inRange(hsv, (0, 85, 110), (8, 255, 255))
        if self.color in ("verde", "auto"):                # verde lima, fino y mezclado con la moqueta azul
            m |= cv2.inRange(hsv, (35, 50, 130), (97, 255, 255))
        if self.color == "amarillo":                       # líneas amarillas (p. ej. animaciones de reglas)
            m |= cv2.inRange(hsv, (18, 90, 120), (34, 255, 255))
        m[int(H * 0.74):] = 0                              # rótulos de TV
        ls = cv2.HoughLinesP(m, 1, np.pi / 180, 30, minLineLength=int(minimo * W), maxLineGap=40)
        if ls is None:
            return []
        azul = cv2.inRange(hsv, (100, 70, 60), (130, 255, 255))   # moqueta de la zona de transición
        out = []
        for l in ls.reshape(-1, 4).astype(float):
            if l[2] < l[0]:
                l = l[[2, 3, 0, 1]]                         # siempre de izquierda a derecha: el signo del lado no cambia
            if abs(np.degrees(np.arctan2(l[3] - l[1], l[2] - l[0]))) >= 35:
                continue
            # la línea está pintada en la moqueta: por encima y por debajo tiene que haber azul (no gradas ni pancartas)
            pts = [(int(l[0] + k * (l[2] - l[0])), int(l[1] + k * (l[3] - l[1]))) for k in (0.2, 0.4, 0.6, 0.8)]
            vec = [azul[min(H - 1, max(0, y + dy)), min(W - 1, max(0, x))] > 0 for x, y in pts for dy in (-12, 12)]
            if np.mean(vec) >= 0.6:
                out.append(l)
        return out

    def actualizar_linea(self, f, t, dx, dy, corte):
        if self.manual is not None:
            l = np.array(self.manual, float)
            self.linea = l[[2, 3, 0, 1]] if l[2] < l[0] else l; return
        if self.linea is not None:
            if corte:
                pred = None
            else:
                pred = self.linea + np.array([dx, dy, dx, dy])
        else:
            pred = None
        cand = self.detectar_linea(f, 0.05)
        if pred is not None:
            pm = np.array([(pred[0] + pred[2]) / 2, (pred[1] + pred[3]) / 2])
            cerca = [c for c in cand if abs(((c[1] + c[3]) / 2) - pm[1]) < 80]
            if not cerca and cand:
                self.lejos += 1
                if self.lejos >= 4:                        # zoom o paneo: la predicción se ha ido; se adopta la detectada
                    cerca = cand
            else:
                self.lejos = 0
            if cerca:
                self.lejos = 0
                nueva = max(cerca, key=lambda c: abs(c[2] - c[0]))
                self.buena = nueva
                self.salto_linea = abs((nueva[1] + nueva[3]) / 2 - pm[1]) > 40   # se ha recolocado: no evaluar cruces
                self.linea, self.t_linea = nueva, t
            else:
                H, W = f.shape[:2]                         # no se ve: sigue con el movimiento de la cámara...
                xs = np.clip(pred[[0, 2]], 0, W)
                dentro = (xs[1] - xs[0]) > 0.08 * W and 0 < (pred[1] + pred[3]) / 2 < H * 0.82
                self.linea = pred if dentro else self.buena   # ...si se sale de imagen, la última detectada de verdad
        elif cand:
            self.linea, self.t_linea = max(cand, key=lambda c: abs(c[2] - c[0])), t
            self.buena = self.linea
            self.salto_linea = True
        else:
            self.linea = self.buena                        # sin detección ni predicción: la última buena del plano

    # ---------- principal ----------
    def procesar(self, f, t):
        H, W = f.shape[:2]
        g = cv2.cvtColor(cv2.resize(f, (320, int(320 * H / W))), cv2.COLOR_BGR2GRAY).astype(np.float32)
        hst = cv2.calcHist([cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2HSV)], [0, 1], None, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hst, hst)
        corte, dx, dy = False, 0.0, 0.0
        if self.prev_h is not None and cv2.compareHist(self.prev_h, hst, cv2.HISTCMP_CORREL) < 0.6:
            corte = True; self.plano += 1; self.persist = False; self.reiniciar_plano(); self.buena = None
        elif self.prev_g is not None:
            (dx, dy), _ = cv2.phaseCorrelate(self.prev_g, g); dx, dy = dx * W / 320, dy * W / 320
        self.prev_g, self.prev_h = g, hst
        self.salto_linea = corte
        self.actualizar_linea(f, t, dx, dy, corte)

        # personas (pose, sin seguimiento) y bicis (con seguimiento: son las que cruzan la línea)
        rp = self.pose.predict(f, conf=0.3, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        rb = self.det.track(f, persist=self.persist, classes=[1], conf=0.25, imgsz=self.imgsz, device=self.device,
                            verbose=False, tracker=str(BASE / "botsort_reid.yaml"))[0]
        self.persist = True
        personas = list(zip(rp.boxes.xyxy.tolist(), rp.keypoints.xy.cpu().numpy(), rp.keypoints.conf.cpu().numpy())) \
            if rp.boxes is not None and len(rp.boxes) else []
        bicis = list(zip(rb.boxes.xyxy.tolist(), rb.boxes.id.int().tolist())) if rb.boxes is not None and rb.boxes.id is not None else []
        img = f.copy()
        if self.linea is not None:
            x1, y1, x2, y2 = map(int, self.linea)
            cv2.line(img, (x1, y1), (x2, y2), (0, 255, 255), 5)
            cv2.putText(img, "LINEA", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        # emparejar cada bici con UNA persona (solape con la mitad baja de la persona)
        def sol(p, b):
            ix = max(0, min(p[2], b[2]) - max(p[0], b[0])); iy = max(0, min(p[3], b[3]) - max((p[1] + p[3]) / 2, b[1]))
            return ix * iy
        pares = sorted(((sol(pp[0], bb[0]), i, j) for i, pp in enumerate(personas) for j, bb in enumerate(bicis)), reverse=True)
        de_bici, usadas = {}, set()
        for v, i, j in pares:
            if v > 0 and j not in de_bici and i not in usadas:
                de_bici[j] = i; usadas.add(i)
        cajas = [pp[0] for pp in personas]
        def tapada(i):
            a = cajas[i]; area = max(1, (a[2] - a[0]) * (a[3] - a[1]))
            return any(max(0, min(a[2], c[2]) - max(a[0], c[0])) * max(0, min(a[3], c[3]) - max(a[1], c[1])) / area > 0.35
                       for k, c in enumerate(cajas) if k != i)

        vivos = set()
        for j, (b, bid) in enumerate(bicis):
            bid = self.plano * 1000 + bid
            vivos.add(bid)
            bh = b[3] - b[1]
            # estado de este fotograma
            e, p = None, None
            if j in de_bici:
                i = de_bici[j]; p, kp, kc = personas[i]
                tob = [kp[k] for k in TOBILLOS if kc[k] > 0.35]
                if not tapada(i):
                    alineada = abs((p[0] + p[2]) / 2 - (b[0] + b[2]) / 2) < 0.2 * max(b[2] - b[0], p[2] - p[0])
                    # montada: la cadera va SOBRE la bici (sillín), claramente por encima de su parte alta;
                    # a pie la cadera queda a la altura de la bici. (Con cámara de frente los tobillos y la
                    # inclinación engañan: medido en París, montadas -0,13…-0,49 / a pie -0,08…+0,11)
                    cad = [kp[k] for k in CADERAS if kc[k] > 0.35]
                    if cad:
                        sobre = (np.mean([c_[1] for c_ in cad]) - b[1]) / bh
                        e = "montada" if alineada and sobre < -0.12 else "a pie"
                    else:
                        e = None
            if e:
                self.estados[bid].append(e)
            hist = list(self.estados[bid])
            est = max(("montada", "a pie"), key=hist.count) if hist else "?"
            self.estado[bid] = est
            # cruce de la línea por la rueda (punto de contacto: centro inferior de la bici)
            punto = ((b[0] + b[2]) / 2, b[3])
            if self.linea is not None and bid not in self.veredicto:
                d = dist(punto, self.linea)
                if self.llegada is None:
                    if abs(d) > 0.5 * bh:
                        self.d_inicio.append(np.sign(d))
                    if len(self.d_inicio) >= 4:
                        self.llegada = 1.0 if sum(self.d_inicio) > 0 else -1.0
                lado_d = np.sign(d) if abs(d) > 0.05 * bh else 0
                if self.llegada is not None and not self.salto_linea and lado_d != 0:
                    ult = self.lado_ult.get(bid)
                    if ult is None and lado_d == -self.llegada and abs(d) < 1.5 * bh:      # relevo de pista
                        for rel in list(self.relevo):
                            if t - rel[0] < 1.0 and np.hypot(punto[0] - rel[1][0], punto[1] - rel[1][1]) < 1.5 * rel[3]:
                                self.relevo.remove(rel)
                                self.pendiente[bid] = t           # cruzó mientras se perdía: se decide con su estado ya pasada la línea
                                break
                    if ult == self.llegada and lado_d == -self.llegada and abs(d) < 1.5 * bh:
                        # estado AL CRUZAR: los 3 últimos fotogramas (se bajan muy cerca de la línea)
                        ultimos = hist[-3:]
                        est = "montada" if len(ultimos) == 3 and all(x == "montada" for x in ultimos) else \
                              ("a pie" if ultimos and ultimos[-1] == "a pie" else ("?" if not ultimos else est))
                        if self.regla == "desmontaje":
                            if est == "montada":
                                self.veredicto[bid] = ("INFRACCION", "cruza la linea montada", t)
                            elif est == "a pie":
                                self.veredicto[bid] = ("LEGAL", "cruza a pie", t)
                            else:
                                self.veredicto[bid] = ("REVISAR", "tapada: no se ve si va montada", t)
                        else:
                            self.veredicto[bid] = ("LEGAL", "cruza a pie y monta despues", t) if est != "montada" \
                                else ("INFRACCION", "cruza la linea ya montada", t)
                    elif self.regla == "montaje" and lado_d == self.llegada and est == "montada" \
                            and hist.count("montada") >= 3 and ult is not None:
                        self.veredicto[bid] = ("INFRACCION", "monta antes de la linea", t)
                    self.lado_ult[bid] = lado_d
                if bid in self.pendiente and len(hist) >= 3 and bid not in self.veredicto:
                    tc = self.pendiente.pop(bid)
                    if self.regla == "desmontaje":
                        self.veredicto[bid] = ("INFRACCION", "cruza la linea montada", tc) if all(x == "montada" for x in hist[:3]) \
                            else ("LEGAL", "cruza a pie", tc)
                    else:
                        self.veredicto[bid] = ("LEGAL", "cruza a pie y monta despues", tc)
                self.visto[bid] = (t, punto, d, bh, hist[-4:])
            # dibujo
            v = self.veredicto.get(bid)
            if v:
                col = ROJO if v[0] == "INFRACCION" else (NARANJA if v[0] == "REVISAR" else VERDE)
                txt = f"{v[0]}: {v[1]}"
            else:
                col, txt = (NARANJA if est == "montada" else GRIS), est
            caja = p if p is not None else b
            x1, y1 = int(min(caja[0], b[0])), int(min(caja[1], b[1]))
            x2, y2 = int(max(caja[2], b[2])), int(max(caja[3], b[3]))
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 4 if v else 2)
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            ty = max(th + 80, y1 - 6)
            cv2.rectangle(img, (x1, ty - th - 8), (x1 + tw + 10, ty + 4), col, -1)
            cv2.putText(img, txt, (x1 + 5, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        # bicis perdidas junto a la línea en el lado de llegada -> posibles relevos
        for k, vis in list(self.visto.items()):
            if k not in vivos and k not in self.veredicto and self.llegada is not None \
                    and np.sign(vis[2]) == self.llegada and abs(vis[2]) < 1.5 * vis[3]:
                self.relevo.append(vis); del self.visto[k]
        self.relevo = [r_ for r_ in self.relevo if t - r_[0] < 1.0]

        infr = [k for k, v in self.veredicto.items() if v[0] == "INFRACCION"]
        rev = sum(1 for v in self.veredicto.values() if v[0] == "REVISAR")
        nombre = "DESMONTAJE" if self.regla == "desmontaje" else "MONTAJE"
        n = len(self.veredicto)
        if infr:
            ver, col = f"{nombre}: INFRACCION ({len(infr)} de {n} cruces)", ROJO
        elif n:
            ver, col = f"{nombre}: LEGAL ({n} cruces" + (f", {rev} a revisar" if rev else "") + ")", VERDE
        else:
            ver, col = f"{nombre}: esperando cruces" + ("" if self.linea is not None else " (sin linea)"), (90, 90, 90)
        cv2.rectangle(img, (0, 0), (W, 70), col, -1)
        cv2.putText(img, ver, (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 4)
        return img, {"veredicto": "INFRACCION" if infr else ("LEGAL" if n else "ESPERANDO"),
                     "cruces": n, "infracciones": len(infr), "revisar": rev, "linea": self.linea is not None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--desde", type=float, default=0); ap.add_argument("--hasta", type=float, default=1e9)
    ap.add_argument("--regla", choices=["desmontaje", "montaje"], default="desmontaje")
    ap.add_argument("--pose", default="yolo11s-pose")
    ap.add_argument("--color", choices=["auto", "rojo", "verde", "amarillo"], default="auto")
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS); cap.set(cv2.CAP_PROP_POS_MSEC, a.desde * 1000)
    W, H = int(cap.get(3)), int(cap.get(4))
    dst = Path(a.video).with_name(Path(a.video).stem + f"_{a.regla}.mp4")
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"avc1"), fps, (W, H))
    m = Linea(regla=a.regla, pose=a.pose, color=a.color)
    while True:
        ok, f = cap.read(); t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not ok or t > a.hasta:
            break
        img, info = m.procesar(f, t)
        out.write(img)
    out.release()
    print(info)
    for k, v in m.veredicto.items():
        print(k, v)
    print(dst)
