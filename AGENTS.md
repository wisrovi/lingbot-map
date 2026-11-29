# AGENTS.md - Contexto Operativo y Arquitectura de LingBot-Map

Este documento define la base de conocimiento y lineamientos operativos para cualquier agente AI que trabaje en este repositorio (`lingbot-map`).

---

## 1. Visión General del Proyecto

**LingBot-Map** es un modelo fundacional *feed-forward* para **reconstrucción 3D y odometría visual densa en streaming (online / tiempo real)** a partir de vídeo monocular o secuencias de imágenes RGB continuas.
- **Autoría del modelo:** Robbyant Team (`robbyant/lingbot-map`).
- **Núcleo de Arquitectura:** **GCT (Geometric Context Transformer)**. Reemplaza las optimizaciones iterativas clásicas (NeRF / Bundle Adjustment / Gaussian Splatting dinámico) por inferencia directa causal feed-forward.
- **Rendimiento:** ~20 FPS (518x378) en GPU NVIDIA moderna usando KV cache paginada (`flashinfer`) o fallback nativo (`SDPA`).
- **Posicionamiento Temporal:** Utiliza 3D RoPE (Rotary Position Embeddings) entrenado sobre ventanas de hasta 320 vistas.

---

## 2. Topología de Archivos y Recursos Locales

- **Modelos y Checkpoints (Descargados en raíz):**
  - `lingbot-map.pt` (4.4 GB): Checkpoint oficial unificado de inferencia.
  - `skyseg.onnx` (168 MB): Modelo ONNX para segmentar y filtrar cielo en exteriores.
- **Secuencias de Imágenes de Prueba:**
  - `example/courthouse/`: 286 frames PNG (arquitectura clásica).
  - `example/university/`: 324 frames PNG (campus).
  - `example/loop/`: 237 frames PNG (trayectoria con cierre de bucle / loop closure).
  - `example/car/william.mp4`: Vídeo de prueba del usuario (720x1280 vertical, 5.242 frames, 30 FPS).
- **Vídeos Generados & Demos:**
  - `videos/*.mp4`: Vídeos convertidos directamente desde las carpetas de `example/`.
  - `videos/official_demos/`:
    - `indoor_travel.MP4` (5.36 GB, 25.000 frames indoor walkthrough).
    - `lingbo_world_frames.mp4` (39.4 MB).
    - `lingbo_world2_frames.mp4` (43.4 MB).

---

## 3. Modos de Inferencia y Estrategias Críticas

### A. Secuencias Cortas / Medianas (≤ 320 frames)
Inferencia causal streaming estándar:
```bash
python demo.py \
    --model_path lingbot-map.pt \
    --video_path /ruta/al/video.mp4 \
    --fps 10 \
    --mask_sky
```

### B. Secuencias Largas (> 500 a > 25.000 frames)
Para evitar el colapso de pose por saturación del 3D RoPE (entrenado en 320 vistas), se debe usar obligatoriamente el modo ventana con keyframing:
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

### C. Flags Clave de `demo.py`
| Flag | Propósito | Recomendación |
|---|---|---|
| `--compile` | Acelera la ejecución con `torch.compile` | Usar en GPU para inferencia prolongada |
| `--use_sdpa` | Fallback de atención si FlashInfer no compila | Usar si falta el compilador JIT CUDA de FlashInfer |
| `--mask_sky` | Filtra puntos infinitos del cielo | Obligatorio en exteriores |
| `--fps` | Tasa de muestreo de vídeo | 6-10 FPS es ideal para reducir redundancia |
| `--keyframe_interval` | Intervalo de fotogramas clave en KV cache | 2 a 6 para ahorrar VRAM y soportar secuencias largas |
| `--port` | Puerto del servidor interactivo Viser | Por defecto `8080` |

---

## 4. Exportación de Modelos 3D (.glb / .ply)

- **Desde la UI Web (Viser en `http://localhost:8080`):**  
  En el menú lateral "GLB Export", definir nombre de archivo y hacer clic en **Export GLB**.
- **Conversión a `.ply` con Python:**
  ```python
  import trimesh
  scene = trimesh.load("export.glb")
  if isinstance(scene, trimesh.Scene):
      mesh_or_cloud = trimesh.util.concatenate(list(scene.geometry.values()))
      mesh_or_cloud.export("scene.ply")
  else:
      scene.export("scene.ply")
  ```

---

## 5. Gotchas y Dependencias del Entorno

1. **GPU y Drivers:**
   - Requiere CUDA funcional (`torch.cuda.is_available() == True`).
   - Si el kernel de Linux se actualiza (ej. a `7.0.0-43-generic`), verificar que el paquete `linux-modules-nvidia-580-open-<kernel>` esté instalado y coincida con el kernel activo.
2. **FlashInfer vs SDPA:**
   - FlashInfer requiere que `gcc`/`nvcc` puedan compilar kernels JIT. Si falla la compilación JIT, usar siempre el flag `--use_sdpa`.
3. **Memoria de Inferencia (`PYTORCH_CUDA_ALLOC_CONF`):**
   - El script configura `expandable_segments:True` automáticamente, salvo cuando se pasa `--compile`, debido a incompatibilidades con `cudagraph_trees` en PyTorch.
