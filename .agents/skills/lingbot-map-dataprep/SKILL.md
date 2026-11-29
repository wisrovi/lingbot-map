---
name: lingbot-map-dataprep
description: Preprocesamiento de vídeos, remuestreo temporal, máscaras ONNX de cielo y preparación de secuencias personalizadas
---

# Skill: LingBot-Map Data Preparation & Video Preprocessing

Esta skill cubre el acondicionamiento óptimo de vídeo y secuencias de imágenes antes de la inferencia, asegurando un ratio de aspecto compatible y filtrado de fondos exteriores.

## 1. Reglas de Ingesta de Vídeo
- **Resolución Objetivo:** LingBot-Map redimensiona las imágenes para que el lado mayor sea típicamente 518px (con parches de 14×14 píxeles: $518 / 14 = 37$ tokens de ancho/alto).
- **Control de FPS:** Los vídeos capturados con smartphones suelen tener 30 o 60 FPS con alta redundancia. El muestreo recomendado para reconstrucción es de **6 a 10 FPS**.
- **Orientación:** Si el vídeo se grabó verticalmente (ej. 720x1280) y requiere rotación:
  ```bash
  python demo.py --video_path video.mp4 --rotate_clockwise_90 ...
  ```

## 2. Inferencia y Caché de Máscaras de Cielo (`skyseg.onnx`)
El modelo `skyseg.onnx` genera máscaras binarias para evitar que los píxeles de nubes y cielo infinito degraden la nube de puntos 3D.
- Las máscaras se cachean automáticamente en `<directorio_imagenes>_sky_masks/`.
- Para inspeccionar las máscaras generadas visualmente:
  ```bash
  python demo.py \
      --image_folder /ruta/imagenes \
      --mask_sky \
      --sky_mask_visualization_dir /ruta/debug_masks/
  ```

## 3. Extracción Manual de Frames con Submuestreo
```python
import cv2, os

def extract_keyframes(video_path, output_dir, target_fps=6):
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / target_fps))
    idx, count = 0, 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            cv2.imwrite(os.path.join(output_dir, f"{count:06d}.jpg"), frame)
            count += 1
        idx += 1
    cap.release()
    print(f"Extraídos {count} frames clave en {output_dir}")
```
