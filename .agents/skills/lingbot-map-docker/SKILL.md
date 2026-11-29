---
name: lingbot-map-docker
description: Procedimientos operativos para construir, desplegar y ejecutar pipelines de reconstrucción 3D y odometría acelerados en Docker (wisrovi/lingbot) en servidores GPU locales y remotos.
---

# Skill: LingBot-Map Docker Production & Remote GPU Pipeline

Esta skill documenta la arquitectura, despliegue y mejores prácticas del contenedor oficial de producción `wisrovi/lingbot` en DockerHub.

---

## 1. Imagen Oficial en DockerHub

- **Repositorio:** `wisrovi/lingbot` ([hub.docker.com/r/wisrovi/lingbot](https://hub.docker.com/r/wisrovi/lingbot))
- **Etiquetas:** `wisrovi/lingbot:v1.1`, `wisrovi/lingbot:latest`
- **Base:** `pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime`
- **Modelos preinstalados:**
  - `/app/lingbot-map.pt` (4.4 GB, modelo unificado GCT)
  - `/app/skyseg.onnx` (168 MB, segmentador de cielo para exteriores)
- **Autor y Mantenimiento:** William Steve Rodriguez Villamizar (`wisrovi.rodriguez@gmail.com` | ORCID: [0009-0005-0710-1861](https://orcid.org/0009-0005-0710-1861))

---

## 2. Ejecución Estándar en 1 Línea

```bash
docker run --gpus all --ipc=host --rm \
    -v $(pwd)/input:/input \
    -v $(pwd)/output:/output \
    wisrovi/lingbot:v1.1
```

> [!IMPORTANT]
> El flag `--ipc=host` es indispensable en PyTorch para evitar fallos por agotamiento de memoria compartida durante la retroproyección de tensores masivos.

---

## 3. Opciones Críticas de Producción y Memoria

### A. Gestión de VRAM en GPUs de 12GB (RTX 3060, etc.)
Para evitar `torch.OutOfMemoryError` en secuencias de más de 300 frames:
- **Descarga a CPU:** En `scripts/docker_pipeline.py`, pasar siempre `output_device=torch.device("cpu")` a `model.inference_windowed(...)`.
- **Ventana temporal:** Usar `window_size=16` o `32`, `overlap_keyframes=4`, `keyframe_interval=2`.

### B. Flag `--keyframes_only_points`
- **Propósito:** Desproyecta puntos 3D solo en los fotogramas clave.
- **Impacto:** Reduce el tamaño del archivo `.ply` de ~240 MB a ~35 MB y acelera la carga en Blender.
- **Gotcha corregido:** La iteración debe calcular `num_frames` usando `images.shape[0] if images.ndim == 4 else images.shape[1]`.

### C. Sky Masking (`--mask_sky`)
- Activado por defecto en la `v1.1`.
- Filtra nubes de puntos basura en el horizonte infinito antes de guardar el modelo 3D.

---

## 4. Despliegue en Servidor Remoto vía SSH

Ejemplo de flujo automatizado:

```bash
# 1. Crear directorios y copiar vídeo
ssh usuario@servidor "mkdir -p ~/lingbot/input ~/lingbot/output"
scp video.mp4 usuario@servidor:~/lingbot/input/

# 2. Descargar imagen y ejecutar en GPU
ssh usuario@servidor "docker pull wisrovi/lingbot:v1.1 && docker run --gpus all --ipc=host --rm \
    -v ~/lingbot/input:/input \
    -v ~/lingbot/output:/output \
    wisrovi/lingbot:v1.1"

# 3. Traer los resultados generados
scp -r usuario@servidor:~/lingbot/output/* ./resultados/
```

---

## 5. Entregables Generados en `/output`

1. `scene_blender.glb`: Malla 3D con esferitas PBR sólidas y cámaras coloreadas para Blender.
2. `scene_full.ply`: Nube de puntos 3D densa con atributos RGB para CloudCompare / MeshLab.
3. `camera_extrinsics.npy`: Trayectoria de cámara SE(3) ($N \times 3 \times 4$).
4. `camera_intrinsics.npy`: Matriz intrínseca de cámara ($N \times 3 \times 3$).
5. `checkpoints/predictions_raw.pt`: Tensores de profundidad y latentes para reprocesamiento offline.
