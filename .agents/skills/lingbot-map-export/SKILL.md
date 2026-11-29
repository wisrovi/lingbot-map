---
name: lingbot-map-export
description: Exportación avanzada 3D (GLB, PLY, OBJ, NPZ), parametrización visual (esferas vs puntos, saturación, brillo, frustums) y serialización de predicciones
---

# Skill: LingBot-Map 3D Export & Conversion

Esta skill cubre todas las vías de exportación y transformación de datos geométricos 3D generados por el modelo (`glb_export.py`, `npz_to_glb.py`, `trimesh`).

## 1. Exportación Programática vía `predictions_to_glb`
```python
from lingbot_map.vis.glb_export import predictions_to_glb

# predictions es el dict devuelto por el modelo:
# {"pts3d": (S, H, W, 3), "colors": (S, H, W, 3), "conf": (S, H, W), "camera_poses": (S, 4, 4)}
scene = predictions_to_glb(
    predictions,
    conf_thresh=1.5,
    export_mode="Spheres",    # 'Spheres' o 'Points'
    sphere_radius=0.015,
    max_sphere_pts=500_000,
    show_cameras=True,
    cam_scale=0.1,
    include_trajectory=True,
    trajectory_radius=0.005,
    sat_boost=1.2,            # Realce de color
    bri_boost=1.1,
    opacity=1.0
)
scene.export("salida.glb")
```

## 2. Conversión Offline desde Archivos `.npz` a `.glb`
Cuando se generan volcados crudos de inferencia:
```bash
python -m demo_render.interactive_viewer.npz_to_glb \
    --input_npz resultado.npz \
    --output escena.glb \
    --max_points 2000000 \
    --conf_thresh 1.2
```

## 3. Conversión Directa de GLB a PLY / OBJ
```python
import trimesh

def export_all_formats(source_glb, base_name):
    scene = trimesh.load(source_glb)
    if isinstance(scene, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(scene.geometry.values()))
    else:
        mesh = scene
## 4. Visualización de Colores y Texturas en Blender y CloudCompare

### A. En Blender (Evitar que se vea gris/amarillo plano)
Por defecto, Blender importa los archivos `.glb` con Vertex Colors en modo de sombreado sólido (*Solid*), lo que oculta los colores reales.
1. En la esquina superior derecha del Viewport 3D, cambiar a **Material Preview** (3ª esfera) o **Rendered** (4ª esfera).
2. O bien, en modo *Solid*, abrir el desplegable de opciones de sombreado (flecha hacia abajo) y en **Color**, seleccionar **Attribute**.

### B. En CloudCompare
1. Seleccionar la nube importada en el árbol de entidades (panel izquierdo).
2. En el panel de **Properties**, buscar la propiedad **Colors** y verificar que esté fijada en **RGB**.

## 5. Conversión de Nube de Puntos a Visor Web Autónomo (Three.js)
Para compartir una reconstrucción sin necesidad de software instalado:
```python
import trimesh, numpy as np

def export_standalone_html(ply_path, html_path, max_points=300000):
    ply = trimesh.load(ply_path)
    pts = np.asarray(ply.vertices)
    cols = np.asarray(ply.colors)[:, :3] / 255.0
    if len(pts) > max_points:
        idx = np.random.choice(len(pts), max_points, replace=False)
        pts, cols = pts[idx], cols[idx]
    # Genera HTML Three.js auto-contenido con OrbitControls
```

```
