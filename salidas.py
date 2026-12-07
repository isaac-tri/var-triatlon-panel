"""Detector de salidas adelantadas desde el pontón (prototipo).

Sigue a cada triatleta con YOLO-pose y mide, en su propio cuerpo, cuánto adelanta la cadera a los
tobillos hacia el agua (independiente de que la cámara se mueva o haga zoom). El primer instante en
que ese adelanto supera un umbral durante varios fotogramas es su ARRANQUE. Los hombros no sirven:
se mueven con brazos y cabeza aunque la triatleta esté quieta.

Reglas de aviso:
  1. ANTES DE BOCINA: arranque < t_bocina - margen      (si se conoce la bocina: --bocina)
  2. ANTES QUE EL GRUPO: arranque < mediana del resto - adelanto   (siempre)

Puestos: se numeran por orden a lo largo del pontón (--bajo derecha|lejos indica dónde está el
puesto más bajo). Con --sorteo puesto->nombre se pone nombre.

Entrada: fichero de vídeo, o cámara/RTSP (--directo) para usar en carrera.
Salida: <nombre>_salidas.mp4 (anotado), <nombre>_salidas.json (arranques y avisos).

Uso:
  python salidas.py pruebas/paris2024/salida.mp4 --desde 70 --hasta 75 --bajo derecha
  python salidas.py pruebas/paris2024/salida_repe.mp4 --desde 3.5 --hasta 9.5 --bajo derecha --base 37 --agua izquierda
  python salidas.py rtsp://camara1 --directo --bocina-tecla   (pulsar B al sonar la bocina)
"""
import argparse, collections, json, time
from pathlib import Path

import cv2, numpy as np
from ultralytics import YOLO

HOMBROS, CADERAS, TOBILLOS = (5, 6), (11, 12), (15, 16)
UMBRAL = 0.10      # adelanto de la cadera sobre los tobillos hacia el agua (en alturas de cuerpo)
SEGUIDOS = 3       # fotogramas seguidos por encima del umbral
MARGEN = 0.10      # s de tolerancia respecto a la bocina (reacción humana mínima ~0,1 s)
ADELANTO = 0.30    # s antes que la mediana del grupo para avisar
SALTO_S = 2.5      # cambio máx. de la señal por segundo (un salto real sube ~0,5/s; un cambio de identidad, de golpe)
ANCHO_MAX = 1.25   # si el rectángulo se ensancha más de esto de un fotograma a otro, ha absorbido a otra persona
INCLINACION = 35   # grados: tronco inclinado = en posición de salida (el público y los jueces están de pie)


def ruta_pose(nombre):
    """yolo11s-pose está en yolo-dorsales; m y l en modelos/."""
    base = Path(__file__).parent
    for r in (base / "modelos" / f"{nombre}.pt", base.parent / "yolo-dorsales" / f"{nombre}.pt"):
        if r.exists():
            return r
    return f"{nombre}.pt"   # ultralytics lo descarga


def medio(kp, idx, conf, cmin=0.4):
    pts = [kp[i] for i in idx if conf[i] >= cmin]
    return np.mean(pts, axis=0) if pts else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fuente")
    ap.add_argument("--desde", type=float, default=0)
    ap.add_argument("--hasta", type=float, default=1e9)
    ap.add_argument("--bocina", type=float, help="segundo del vídeo en que suena la bocina")
    ap.add_argument("--bocina-tecla", action="store_true", help="en directo: pulsar B cuando suene")
    ap.add_argument("--bajo", choices=["derecha", "izquierda"], default="derecha", help="lado de la imagen del puesto más bajo")
    ap.add_argument("--agua", choices=["derecha", "izquierda"], default="derecha", help="lado de la imagen hacia el que saltan")
    ap.add_argument("--base", type=int, default=1, help="número del puesto más bajo visible")
    ap.add_argument("--sorteo", help="json {puesto: nombre}")
    ap.add_argument("--directo", action="store_true")
    a = ap.parse_args()

    sorteo = {int(k): v for k, v in json.load(open(a.sorteo)).items()} if a.sorteo else {}
    modelo = YOLO("yolo11s-pose.pt")
    cap = cv2.VideoCapture(a.fuente)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    if not a.directo:
        cap.set(cv2.CAP_PROP_POS_MSEC, a.desde * 1000)
    W, H = int(cap.get(3)), int(cap.get(4))
    nombre = Path(a.fuente).stem if not a.directo else time.strftime("directo_%H%M%S")
    dst = Path(a.fuente).parent / f"{nombre}_salidas.mp4" if not a.directo else Path(f"{nombre}_salidas.mp4")
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"avc1"), fps, (W, H))

    base = {}                                   # id -> lista de vectores en reposo
    racha = collections.Counter()
    arranque = {}                               # id -> t
    pos_pie = collections.defaultdict(list)     # id -> posiciones de tobillos (para numerar puestos)
    bocina = a.bocina
    t0_real = time.time()
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = (time.time() - t0_real) if a.directo else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t > a.hasta:
            break
        r = modelo.track(f, persist=True, conf=0.25, imgsz=1280, device="mps", verbose=False,
                         tracker="botsort.yaml")[0]
        img = f.copy()
        if r.boxes is not None and r.boxes.id is not None:
            K = r.keypoints.xy.cpu().numpy(); C = r.keypoints.conf.cpu().numpy()
            for caja, tid, kp, cf in zip(r.boxes.xyxy.int().tolist(), r.boxes.id.int().tolist(), K, C):
                h, tb = medio(kp, CADERAS, cf), medio(kp, TOBILLOS, cf)
                sentido = 1 if a.agua == "derecha" else -1
                x1, y1, x2, y2 = caja
                alto = max(y2 - y1, 1)
                if h is not None and tb is not None and tid not in arranque:
                    v = sentido * (h[0] - tb[0]) / alto    # adelanto de la cadera hacia el agua
                    pos_pie[tid].append(tb)
                    b = base.setdefault(tid, [])
                    if len(b) < int(0.6 * fps):            # 0,6 s para fijar su postura de reposo
                        b.append(v)
                    else:
                        d = v - np.median(b)                  # solo cuenta hacia delante
                        racha[tid] = racha[tid] + 1 if d > UMBRAL else 0
                        if racha[tid] >= SEGUIDOS:
                            arranque[tid] = round(t - (SEGUIDOS - 1) / fps, 2)
                col = (0, 0, 255) if tid in arranque else (255, 200, 0)
                cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
                cv2.putText(img, f"#{tid}" + (f" {arranque[tid]:.2f}s" if tid in arranque else ""),
                            (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
        cv2.rectangle(img, (0, 0), (W, 64), (0, 0, 0), -1)
        txt = f"t = {t:6.2f} s   arrancadas {len(arranque)}"
        if bocina is not None:
            txt += f"   bocina {bocina:.2f} s" + ("  YA SONO" if t >= bocina else "")
        cv2.putText(img, txt, (16, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3)
        out.write(img)
        if a.directo:
            cv2.imshow("salidas", cv2.resize(img, (W // 2, H // 2)))
            k = cv2.waitKey(1) & 0xFF
            if k == ord("b") and a.bocina_tecla:
                bocina = t
            if k == ord("q"):
                break
    out.release()

    # puestos: ordenar por posición media de los pies a lo largo del pontón (eje x de la imagen)
    ids = [i for i in pos_pie if len(pos_pie[i]) >= 5]
    orden = sorted(ids, key=lambda i: np.median([p[0] for p in pos_pie[i]]), reverse=(a.bajo == "derecha"))
    puesto = {i: a.base + n for n, i in enumerate(orden)}

    ts = [arranque[i] for i in arranque if i in puesto]
    mediana = float(np.median(ts)) if ts else None
    filas, avisos = [], []
    for i in orden:
        t_a = arranque.get(i)
        fila = {"id": i, "puesto": puesto[i], "nombre": sorteo.get(puesto[i], ""), "arranque": t_a}
        if t_a is not None:
            if bocina is not None and t_a < bocina - MARGEN:
                avisos.append({**fila, "regla": "antes de bocina", "por": round(bocina - t_a, 2)})
            others = [arranque[j] for j in arranque if j != i and j in puesto]
            if len(others) >= 2 and t_a < np.median(others) - ADELANTO:
                avisos.append({**fila, "regla": "antes que el grupo", "por": round(float(np.median(others)) - t_a, 2)})
        filas.append(fila)
    res = {"fuente": a.fuente, "bocina": bocina, "mediana_arranque": mediana, "triatletas": filas, "avisos": avisos,
           "umbral": UMBRAL, "adelanto": ADELANTO, "margen": MARGEN}
    Path(str(dst).replace(".mp4", ".json")).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"{len(filas)} triatletas seguidas, {len(arranque)} arranques, mediana {mediana}")
    for f_ in filas:
        print(f"  puesto {f_['puesto']:>3} #{f_['id']:<4} {f_['nombre']:<24} arranque {f_['arranque']}")
    print("AVISOS:" if avisos else "Sin avisos.")
    for av in avisos:
        print(f"  ⚠ puesto {av['puesto']} #{av['id']} {av['nombre']}  {av['regla']}  ({av['por']} s)")


class Salidas:
    """Versión en directo para el panel (localhost:8091): procesar(fotograma, t) -> (imagen, info)."""

    def __init__(self, agua="derecha", device="mps", exigir_bocina=True, imgsz=960, pose="yolo11s-pose"):
        self.modelo = YOLO(str(ruta_pose(pose)))
        self.device, self.agua = device, agua
        self.exigir_bocina = exigir_bocina   # False en vídeos sin bocina conocida: solo regla de grupo
        self.imgsz = imgsz
        self.reiniciar()

    def reiniciar(self):
        self.base, self.racha, self.arranque = {}, collections.Counter(), {}
        self.pos_x = collections.defaultdict(list)
        self.x_ref = {}                       # posición de cada una antes de salir (fija el número de puesto)
        self.v_prev, self.ancho_prev = {}, {}
        self.en_posicion = collections.Counter()   # fotogramas en posición de salida
        self.saltos = collections.Counter()
        self.bocina, self.avisos, self.persist, self.t_ult = None, {}, False, None

    def marcar_bocina(self, t):
        self.bocina = t
        self.avisos = {k: m for k, m in self.avisos.items() if m != "arranca sin bocina"}
        for tid, ta in self.arranque.items():   # quien ya había arrancado antes de la bocina
            if ta < t - MARGEN:
                self.avisos[tid] = f"antes de bocina ({t - ta:.2f} s)"

    def puestos(self):
        for i, xs in self.pos_x.items():      # se fija con sus 8 primeras posiciones (aún quieta)
            if i not in self.x_ref and len(xs) >= 8:
                self.x_ref[i] = float(np.median(xs[:8]))
        orden = sorted(self.x_ref, key=self.x_ref.get, reverse=(self.agua == "izquierda"))
        return {i: n + 1 for n, i in enumerate(orden)}

    def pendiente(self, tid):
        """Sin bocina: quien sale antes de que haya grupo (3 salidas) queda en espera de juicio."""
        return self.bocina is None and not self.exigir_bocina and len(self.arranque) < 3

    def procesar(self, f, t):
        H, W = f.shape[:2]
        dt = (t - self.t_ult) if self.t_ult else 0.1
        self.t_ult = t
        n_base = max(3, int(0.6 / max(dt, 0.02)))      # ~0,6 s de reposo
        r = self.modelo.track(f, persist=self.persist, conf=0.25, imgsz=self.imgsz, device=self.device,
                              verbose=False, tracker="botsort.yaml")[0]
        self.persist = True
        sentido = 1 if self.agua == "derecha" else -1
        img = f.copy()
        cajas = []
        if r.boxes is not None and r.boxes.id is not None:
            K = r.keypoints.xy.cpu().numpy(); C = r.keypoints.conf.cpu().numpy()
            for caja, tid, kp, cf in zip(r.boxes.xyxy.int().tolist(), r.boxes.id.int().tolist(), K, C):
                cad, tb, hom = medio(kp, CADERAS, cf), medio(kp, TOBILLOS, cf), medio(kp, HOMBROS, cf)
                alto = max(caja[3] - caja[1], 1)
                ancho = max(caja[2] - caja[0], 1)
                # ¿en posición de salida? (tronco inclinado hacia delante)
                if hom is not None and cad is not None and tid not in self.arranque:
                    dx, dy = abs(hom[0] - cad[0]), abs(hom[1] - cad[1]) + 1e-6
                    if np.degrees(np.arctan2(dx, dy)) > INCLINACION:
                        self.en_posicion[tid] += 1
                if self.en_posicion[tid] < 3 and tid not in self.arranque:
                    continue                                   # público, jueces, gente de pie: fuera
                if tb is not None:
                    self.pos_x[tid].append(tb[0])
                if cad is not None and tb is not None and tid not in self.arranque:
                    v = sentido * (cad[0] - tb[0]) / alto
                    salto = tid in self.v_prev and abs(v - self.v_prev[tid]) > SALTO_S * dt
                    ensancha = tid in self.ancho_prev and ancho > ANCHO_MAX * self.ancho_prev[tid]
                    self.v_prev[tid], self.ancho_prev[tid] = v, ancho
                    if salto or ensancha:                      # cambio de identidad: no es una salida
                        self.racha[tid] = 0; self.base[tid] = []; self.saltos[tid] += 1
                        cajas.append((caja, tid)); continue
                    b = self.base.setdefault(tid, [])
                    if len(b) < n_base:
                        b.append(v)
                    else:
                        self.racha[tid] = self.racha[tid] + 1 if v - np.median(b) > UMBRAL else 0
                        if self.racha[tid] >= SEGUIDOS:
                            ta = t - (SEGUIDOS - 1) * dt
                            self.arranque[tid] = ta
                            if self.bocina is not None and ta < self.bocina - MARGEN:
                                self.avisos[tid] = f"antes de bocina ({self.bocina - ta:.2f} s)"
                            elif self.bocina is None and self.exigir_bocina:
                                self.avisos[tid] = "arranca sin bocina"
                cajas.append((caja, tid))
        # regla de grupo: claramente antes que el resto
        if len(self.arranque) >= 3:
            for tid, ta in self.arranque.items():
                # referencia = primera oleada del resto (no la mediana: las rezagadas la retrasan)
                otros = sorted(x for j, x in self.arranque.items() if j != tid)
                ref = otros[min(len(otros) - 1, max(1, len(otros) // 4))]
                if ta < ref - ADELANTO and tid not in self.avisos:
                    self.avisos[tid] = f"antes que el grupo ({ref - ta:.2f} s)"
        pu = self.puestos()
        VERDE, ROJO, GRIS = (0, 200, 0), (0, 0, 230), (170, 170, 170)
        for (x1, y1, x2, y2), tid in cajas:
            if tid in self.avisos:
                col, txt = ROJO, f"P{pu.get(tid, '?')} NULA"
            elif tid in self.arranque and self.pendiente(tid):
                col, txt = (0, 140, 255), f"P{pu.get(tid, '?')} SALE"
            elif tid in self.arranque:
                col, txt = VERDE, f"P{pu.get(tid, '?')} LEGAL"
                if self.bocina:
                    txt += f" {self.arranque[tid] - self.bocina:+.2f}s"
            else:
                col, txt = GRIS, f"P{pu.get(tid, '?')}"
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 4 if col != GRIS else 2)
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            ty = max(th + 10, y1 - 6)
            cv2.rectangle(img, (x1, ty - th - 8), (x1 + tw + 10, ty + 4), col, -1)
            cv2.putText(img, txt, (x1 + 5, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        # franja de veredicto
        if self.avisos:
            nulas = sorted(pu.get(i, 0) for i in self.avisos)
            veredicto, col = "SALIDA NULA  ·  " + ", ".join(f"P{n}" for n in nulas), ROJO
        elif self.arranque and self.pendiente(None):
            veredicto, col = "SALIENDO...", (0, 140, 255)
        elif self.arranque or self.bocina is not None:
            veredicto, col = "SALIDA LEGAL", VERDE
        else:
            veredicto, col = "PREPARADOS", (90, 90, 90)
        cv2.rectangle(img, (0, 0), (W, 70), col, -1)
        cv2.putText(img, veredicto, (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.7, (255, 255, 255), 4)
        info = ("bocina: esperando" if self.bocina is None else f"bocina hace {t - self.bocina:.1f} s") + \
               f"  |  salen {len(self.arranque)}  |  agua -> {self.agua}"
        (iw, _), _ = cv2.getTextSize(info, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.putText(img, info, (W - iw - 16, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        lista = [{"puesto": pu.get(i), "id": i, "motivo": m,
                  "arranque": round(self.arranque[i] - self.bocina, 2) if self.bocina and i in self.arranque else None}
                 for i, m in self.avisos.items()]
        return img, {"arrancadas": len(self.arranque), "avisos": sorted(lista, key=lambda x: x["puesto"] or 999),
                     "bocina": self.bocina is not None, "agua": self.agua,
                     "veredicto": "NULA" if self.avisos else ("LEGAL" if self.arranque or self.bocina is not None else "PREPARADOS")}


if __name__ == "__main__":
    main()
