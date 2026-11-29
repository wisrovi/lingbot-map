---
name: lingbot-map-viser
description: Control, personalización y servidor interactivo 3D Viser en navegador web, gestión de frustums, streaming en tiempo real y UI
---

# Skill: LingBot-Map Interactive Viser Viewer & UI

Esta skill documenta la integración del servidor visual interactivo basado en [viser](https://github.com/nerfstudio-project/viser) implementado en `lingbot_map/vis/point_cloud_viewer.py` y `viser_wrapper.py`.

## 1. Topología del Servidor Web
- **Puerto:** Por defecto `8080` (modificable con `--port <NUM>`).
- **Acceso:** `http://localhost:8080` o `http://<IP_LOCAL>:8080` a través de red local.
- **Protocolo:** WebSocket bidireccional para streaming de nubes de puntos y matrices de cámara en tiempo real.

## 2. Controles de la Interfaz Web
- **Folder / Camera Controls:**
  - Visualización de la trayectoria de cámara con pirámides (frustums) renderizadas frame a frame.
  - Alternar entre vista libre orbital o vista en primera persona anclada a la cámara del vídeo.
- **Point Cloud Settings:**
  - `Confidence Threshold`: Control deslizante para limpiar ruido en tiempo real sin recalcular la inferencia.
  - `Point Size`: Ajuste del tamaño visual de los píxeles 3D.
- **Panel GLB Export:**
  - Exportación con 1 clic directamente desde el navegador a disco sin necesidad de scripts externos.

## 3. Despliegue en Servidores Remotos (Headless / SSH Port Forwarding)
Si LingBot-Map se ejecuta en una máquina remota o servidor con GPU:
```bash
# En el servidor:
python demo.py --model_path lingbot-map.pt --video_path video.mp4 --port 8080

## 4. Manejo de Nubes Masivas (>10M de Puntos) en Viser
Cuando la nube supera los 5-10 millones de puntos, enviar la totalidad por WebSocket puede saturar el cliente web o provocar desconexiones del navegador.
- **Submuestreo para Web:** Reducir a 2.000.000 - 3.000.000 de puntos para el visor interactivo web mientras se conserva el `.ply` denso intacto en disco:
```python
if len(points) > 3_000_000:
    idx = np.random.choice(len(points), 3_000_000, replace=False)
    points, colors = points[idx], colors[idx]
server.scene.add_point_cloud("/scene", points=points, colors=colors, point_size=0.004)
```
- **Alternativa Three.js HTML:** Para visualización instantánea sin dependencias de servidor ni procesos en segundo plano, usar el exportador autónomo `visor_coche_3d.html`.

```
