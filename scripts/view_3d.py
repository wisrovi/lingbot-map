#!/usr/bin/env python3
"""
scripts/view_3d.py

Visor 3D interactivo en navegador web ultra-fluido (Viser) para el coche reconstruido.
Permite inspeccionar la nube de puntos con colores RGB reales y navegar en 3D con órbita, pan y zoom.
"""

import sys
import time
import trimesh
import numpy as np
import viser

def main():
    ply_path = sys.argv[1] if len(sys.argv) > 1 else "car_360_preview_1m.ply"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8088
    max_pts = int(sys.argv[3]) if len(sys.argv) > 3 else 3000000

    print(f"Cargando nube de puntos desde {ply_path}...")
    ply = trimesh.load(ply_path)
    points = np.asarray(ply.vertices)
    colors = np.asarray(ply.colors)[:, :3]

    if len(points) > max_pts:
        print(f"Submuestreando de {len(points):,} a {max_pts:,} puntos para renderizado web a 60 FPS...")
        idx = np.random.choice(len(points), max_pts, replace=False)
        points = points[idx]
        colors = colors[idx]

    print(f"Iniciando servidor interactivo Viser en http://localhost:{port}...")
    server = viser.ViserServer(host="0.0.0.0", port=port)

    # Añadir nube de puntos a Viser
    server.scene.add_point_cloud(
        name="/car_scene",
        points=points,
        colors=colors,
        point_size=0.004,
        point_shape="circle",
    )

    # Configuración de controles en UI
    gui_size = server.gui.add_slider("Tamaño de punto", min=0.001, max=0.02, step=0.001, initial_value=0.004)
    @gui_size.on_update
    def _(_):
        server.scene.add_point_cloud(
            name="/car_scene",
            points=points,
            colors=colors,
            point_size=gui_size.value,
            point_shape="circle",
        )

    print(f"\n=======================================================")
    print(f" ¡VISOR 3D LISTO! Abre en tu navegador:")
    print(f" 👉 http://localhost:{port}")
    print(f"=======================================================\n")

    while True:
        time.sleep(1)

if __name__ == "__main__":
    main()
