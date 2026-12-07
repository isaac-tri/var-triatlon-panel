# El VAR del triatlón · panel en directo

Panel web que lee vídeo en directo (webcams públicas de la Comunitat Valenciana o la cámara de un iPhone),
detecta y sigue objetos con YOLO y devuelve el vídeo anotado en el navegador. Parte del proyecto
«El VAR del triatlón»: además de tráfico, tiene modos para salidas desde el pontón y la línea de montaje.

## Cómo funciona

```
ffmpeg (HLS de la webcam o cámara AVFoundation)
   └─> fotogramas 1280×720 a 10 fps
         └─> modelo elegido (YOLO11 / RF-DETR / YOLOE / modos triatlón)
               └─> seguimiento (BoT-SORT con ReID o ByteTrack) + recuento por clase
                     └─> fotograma dibujado → MJPEG  ──>  web/video.html  (http://localhost:8091)
```

| Archivo | Qué hace |
|---|---|
| `live_video.py` | Servidor HTTP, lectura de cámaras con ffmpeg, carga de modelos, dibujo y recuentos |
| `salidas.py` | Modo «Salidas (pontón)»: pose de cada triatleta y aviso de salida adelantada |
| `bocina.py` | Detecta la bocina de salida por el micrófono del iPhone (modo salidas) |
| `montaje.py` | Modo «Línea montaje/desmontaje»: detecta la línea y si el triatleta va montado o a pie |
| `botsort_reid.yaml` | Configuración del seguidor BoT-SORT con re-identificación |
| `modelos/clases_es.json` | Traducción al castellano de las clases (YOLOE, 4.585 clases) |
| `web/video.html` | Interfaz: vídeo, botones de cámara y modelo, contadores |

## Modelos

Se eligen desde el panel o con `?modelo=`:

- `yolo11s`, `yolo11m`, `yolo11l`: personas, bicis, coches, motos, autobuses y camiones.
- `rfdetr`: RF-DETR M (transformer).
- `todo`: YOLO11s con las 80 clases COCO.
- `yoloe`: YOLOE sin indicaciones, detecta cualquier objeto (vocabulario LVIS).
- `salidas`, `montaje`: modos de triatlón.

Los pesos (`*.pt`) no están en el repositorio: ultralytics descarga los oficiales la primera vez.

## Arrancar

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python live_video.py
```

Abrir http://localhost:8091. Cámara: botones del panel o `?cam=AlicanteExplanada`.

- Pensado para Mac con Apple Silicon (`device="mps"`). En otro equipo, cambiar a `"cpu"` o `"cuda"`.
- Cámara iPhone: con Continuity Camera el iPhone aparece como cámara del Mac y se elige con el botón «iPhone».
- Compartir fuera de casa: si existe un archivo `.panel_clave`, quien entre por un túnel de Cloudflare
  (`cloudflared tunnel --url http://localhost:8091`) tendrá que poner usuario `var` y esa contraseña.

Imágenes de las webcams: Generalitat Valenciana (streaming.comunitatvalenciana.com).
