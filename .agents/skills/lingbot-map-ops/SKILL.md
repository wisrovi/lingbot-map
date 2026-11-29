---
name: lingbot-map-ops
description: Procedimientos operativos, comandos de inferencia, trucos de memoria y exportación 3D para LingBot-Map
---

# Skill: LingBot-Map Operations & 3D Reconstruction

Esta skill proporciona las directrices exactas y atajos de comandos para ejecutar, depurar y exportar reconstrucciones 3D con LingBot-Map.

## 1. Verificación Rápida de Entorno
Antes de cualquier inferencia, verificar que el hardware y los pesos estén listos:

```bash
# Comprobar CUDA
python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA no disponible'; print('GPU lista:', torch.cuda.get_device_name(0))"

# Comprobar pesos locales
test -f lingbot-map.pt && test -f skyseg.onnx && echo "Pesos OK"
```

## 2. Inferencia Interactiva Óptima según el Tipo de Vídeo

### Caso A: Vídeo Largo de Recorrido (como `example/car/william.mp4`)
Para vídeos de más de 1.000 frames o varios minutos de grabación:
```bash
python demo.py \
    --model_path lingbot-map.pt \
    --video_path example/car/william.mp4 \
    --fps 6 \
    --mode windowed \
    --window_size 128 \
    --overlap_keyframes 16 \
    --keyframe_interval 2 \
    --mask_sky \
    --port 8080
```
- Submuestrear con `--fps 6` evita procesar frames redundantes donde la cámara apenas se desplaza.
- `--keyframe_interval 2` mantiene la memoria de la KV cache controlada.

### Caso B: Secuencias de prueba incluidas (`example/courthouse`, `example/university`, `example/loop`)
```bash
python demo.py \
    --model_path lingbot-map.pt \
    --image_folder example/courthouse \
    --mask_sky \
    --port 8080
```

## 3. Conversión de Imágenes a Vídeo
Si el usuario aporta una carpeta de imágenes (`.png` / `.jpg`) y requiere un `.mp4`:
```python
import cv2, glob, sys

def folder_to_mp4(folder, out_mp4, fps=10):
    imgs = sorted(glob.glob(f"{folder}/*.png") + glob.glob(f"{folder}/*.jpg"))
    if not imgs:
        raise ValueError(f"No hay imágenes en {folder}")
    sample = cv2.imread(imgs[0])
    h, w, _ = sample.shape
    out = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for f in imgs:
        out.write(cv2.imread(f))
    out.release()
    print(f"Vídeo generado: {out_mp4}")
```

## 4. Exportación Automática a `.ply` desde `.glb`
Cuando se exporta la escena desde Viser (`export.glb`) o vía `demo_render/batch_demo.py --save_glb`:
```python
import trimesh

def glb_to_ply(glb_path, ply_path):
    scene = trimesh.load(glb_path)
    if isinstance(scene, trimesh.Scene):
        mesh_or_cloud = trimesh.util.concatenate(list(scene.geometry.values()))
        mesh_or_cloud.export(ply_path)
    else:
        scene.export(ply_path)
    print(f"PLY guardado con éxito: {ply_path}")
```
