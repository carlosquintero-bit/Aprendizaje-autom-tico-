""Detector de personas con YOLO (modelo preentrenado en COCO)."""
import cv2
import numpy as np
from ultralytics import YOLO

CLASE_PERSONA = 0  # índice de "person" en COCO
UMBRAL = 0.5


def cargar_imagen(ruta):
    # np.fromfile permite rutas con acentos en Windows
    img = cv2.imdecode(np.fromfile(ruta, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("No se pudo leer la imagen")
    return img


class DetectorPersonas:
    def __init__(self):
        # Se descarga automáticamente la primera vez
        self.modelo = YOLO("yolov8n.pt")

    def predecir(self, img):
        """Regresa (hay_persona, confianza_maxima, cantidad)."""
        res = self.modelo.predict(
            img, classes=[CLASE_PERSONA], conf=0.05, verbose=False
        )[0]
        confs = [float(c) for c in res.boxes.conf]
        prob = max(confs, default=0.0)
        cantidad = sum(c >= UMBRAL for c in confs)
        return cantidad > 0, prob, cantidad
