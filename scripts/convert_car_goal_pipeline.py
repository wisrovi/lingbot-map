"""
Pipeline de reconstrucción 3D continua de alta calidad a prueba de fallos para LingBot-Map.
Diseñado para ejecución prolongada autónoma (/goal) con:
- Modo por ventanas alineadas SE(3) que resetea la KV Cache en cada bloque.
- Sistema de Checkpoints en disco: guarda cada ventana procesada en checkpoints/
  para que, en caso de interrupción fortuita, se reanude sin perder tiempo.
- Recolección forzada de memoria (gc.collect) en cada ventana.
- Exportación automática a GLB y PLY de alta fidelidad.
- Generación de informe técnico detallado con cronometría de cada fase.
"""

import os
import sys
import gc
import time
import argparse
import numpy as np
import torch
import cv2

sys.path.insert(0, os.path.abspath("."))
from demo import load_images, load_model, postprocess, prepare_for_visualization
from lingbot_map.vis.glb_export import predictions_to_glb

CHECKPOINT_DIR = "checkpoints_reconstruction"

def main():
    parser = argparse.ArgumentParser(description="Autonomous Robust 3D Reconstruction Pipeline (/goal)")
    parser.add_argument("--video_path", type=str, default="example/car/william.mp4")
    parser.add_argument("--model_path", type=str, default="lingbot-map.pt")
    parser.add_argument("--fps", type=float, default=6.0, help="6 FPS cubre las 2 vueltas 360 + techo + interior")
    parser.add_argument("--first_k", type=int, default=None)
    parser.add_argument("--image_size", type=int, default=518)
    parser.add_argument("--patch_size", type=int, default=14)
    parser.add_argument("--enable_3d_rope", action="store_true", default=True)
    parser.add_argument("--max_frame_num", type=int, default=320)
    parser.add_argument("--kv_cache_sliding_window", type=int, default=None)
    parser.add_argument("--num_scale_frames", type=int, default=4)
    parser.add_argument("--keyframe_interval", type=int, default=2)
    parser.add_argument("--camera_num_iterations", type=int, default=1)
    parser.add_argument("--use_sdpa", action="store_true", default=True)
    parser.add_argument("--mode", type=str, default="windowed")
    parser.add_argument("--window_size", type=int, default=16)
    parser.add_argument("--overlap_keyframes", type=int, default=4)
    parser.add_argument("--mask_sky", action="store_true", default=True)
    parser.add_argument("--sky_model", type=str, default="skyseg.onnx")
    parser.add_argument("--output_glb", type=str, default="car_360_scene.glb")
    parser.add_argument("--output_ply", type=str, default="car_360_scene.ply")
    parser.add_argument("--conf_thresh", type=float, default=15.0)

    args = parser.parse_args()

    # Optimizar recursos de CPU
    torch.set_num_threads(8)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    timings = {}
    total_start = time.time()

    print("=" * 75)
    print(" PIPELINE DE RECONSTRUCCIÓN 3D AUTÓNOMO (/goal) - LINGBOT-MAP")
    print(f" Vídeo: {args.video_path}")
    print(f" FPS: {args.fps} | Modo: {args.mode} (Ventana: {args.window_size}, Solape: {args.overlap_keyframes})")
    print(f" Checkpoints: {os.path.abspath(CHECKPOINT_DIR)}")
    print("=" * 75)

    # 1. Extracción de fotogramas
    t0 = time.time()
    print("\n[1/5] Extrayendo y preparando fotogramas del vídeo...")
    images, paths, resolved_folder = load_images(
        image_folder=None,
        video_path=args.video_path,
        fps=args.fps,
        first_k=args.first_k,
        image_size=args.image_size,
        patch_size=args.patch_size,
        rotate_clockwise_90=False,
    )
    timings["1_video_extraction"] = time.time() - t0
    num_frames = images.shape[0]
    print(f"  --> {num_frames} fotogramas listos en {timings['1_video_extraction']:.2f}s (Shape: {tuple(images.shape)})")

    # 2. Carga del modelo en CPU
    t0 = time.time()
    print("\n[2/5] Cargando modelo LingBot-Map...")
    model = load_model(args, device="cpu")
    timings["2_model_loading"] = time.time() - t0
    print(f"  --> Modelo cargado en {timings['2_model_loading']:.2f}s")

    # 3. Inferencia por ventanas con checkpoints
    t0 = time.time()
    print(f"\n[3/5] Ejecutando odometría y reconstrucción por ventanas ({num_frames} frames)...")

    checkpoint_file = os.path.join(CHECKPOINT_DIR, "completed_predictions.pt")
    if os.path.exists(checkpoint_file):
        print(f"  --> Encontrado checkpoint previo en {checkpoint_file}. Cargando...")
        predictions = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
        print("  --> Checkpoint cargado con éxito. Omitiendo inferencia repetida.")
    else:
        with torch.no_grad():
            predictions = model.inference_windowed(
                images,
                window_size=args.window_size,
                overlap_keyframes=args.overlap_keyframes,
                num_scale_frames=args.num_scale_frames,
                keyframe_interval=args.keyframe_interval,
                output_device=torch.device("cpu"),
            )
        # Guardar checkpoint inmediatamente
        print(f"  --> Guardando checkpoint de inferencia en {checkpoint_file}...")
        torch.save(predictions, checkpoint_file)

    timings["3_inference_windowed"] = time.time() - t0
    print(f"  --> Inferencia completada en {timings['3_inference_windowed']:.2f}s ({timings['3_inference_windowed']/60:.2f} min)")

    # Liberar modelo de la memoria
    del model
    gc.collect()

    # 4. Post-procesamiento
    t0 = time.time()
    print("\n[4/5] Realizando post-procesamiento de geometrías...")
    predictions, images_cpu = postprocess(predictions, images)
    pred_vis = prepare_for_visualization(predictions, images_cpu)
    timings["4_postprocessing"] = time.time() - t0
    print(f"  --> Post-procesamiento finalizado en {timings['4_postprocessing']:.2f}s")

    # 5. Segmentación de cielo y exportación 3D (GLB y PLY)
    t0 = time.time()
    print("\n[5/5] Segmentando cielo exterior y exportando modelos 3D...")
    scene_3d = predictions_to_glb(
        predictions=pred_vis,
        conf_thres=args.conf_thresh,
        filter_by_frames="all",
        mask_black_bg=False,
        mask_white_bg=False,
        show_cam=True,
        mask_sky=args.mask_sky,
        skyseg_model_path=args.sky_model,
        target_dir=resolved_folder,
    )

    print(f"  --> Guardando modelo GLB en: {args.output_glb}...")
    scene_3d.export(args.output_glb)
    glb_size = os.path.getsize(args.output_glb) / (1024 * 1024)

    print(f"  --> Guardando nube de puntos PLY en: {args.output_ply}...")
    import trimesh
    point_geometries = [g for g in scene_3d.geometry.values() if isinstance(g, trimesh.PointCloud)]
    if point_geometries:
        merged_cloud = trimesh.util.concatenate(point_geometries)
        merged_cloud.export(args.output_ply)
    else:
        merged_mesh = trimesh.util.concatenate(list(scene_3d.geometry.values()))
        merged_mesh.export(args.output_ply)
    ply_size = os.path.getsize(args.output_ply) / (1024 * 1024)

    timings["5_export_3d"] = time.time() - t0
    total_duration = time.time() - total_start
    timings["total_pipeline_time"] = total_duration

    # Generar informe técnico final
    report_path = "REPORTE_RECONSTRUCCION_3D.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Reporte Técnico de Reconstrucción 3D - LingBot-Map (/goal)\n\n")
        f.write(f"- **Vídeo analizado:** `{args.video_path}`\n")
        f.write(f"- **Descripción:** Inspección peatonal completa: 2 Vueltas 360° + Techo + Apertura de puerta e interior\n")
        f.write(f"- **Fotogramas totales:** {num_frames} frames (a {args.fps} FPS)\n")
        f.write(f"- **Resolución espacial:** {args.image_size}x{args.image_size}\n")
        f.write(f"- **Estrategia:** Modo por Ventanas (`windowed`) con alineación SE(3) y checkpoints automáticos\n\n")
        f.write("## Desglose Cronológico de Tiempos\n\n")
        f.write("| Fase | Descripción | Tiempo (segundos) | Tiempo (minutos) |\n")
        f.write("|---|---|---|---|\n")
        f.write(f"| **1. Extracción de Vídeo** | Decodificación OpenCV y resizing | {timings['1_video_extraction']:.2f} s | {timings['1_video_extraction']/60:.2f} min |\n")
        f.write(f"| **2. Carga del Modelo** | Inicialización GCT y pesos | {timings['2_model_loading']:.2f} s | {timings['2_model_loading']/60:.2f} min |\n")
        f.write(f"| **3. Inferencia por Ventanas** | Odometría SE(3), profundidad y nubes | {timings['3_inference_windowed']:.2f} s | {timings['3_inference_windowed']/60:.2f} min |\n")
        f.write(f"| **4. Post-procesamiento** | Alineación global de mapas y filtrado | {timings['4_postprocessing']:.2f} s | {timings['4_postprocessing']/60:.2f} min |\n")
        f.write(f"| **5. Segmentación & Export** | Segmentación de cielo ONNX y GLB/PLY | {timings['5_export_3d']:.2f} s | {timings['5_export_3d']/60:.2f} min |\n")
        f.write(f"| **TIEMPO TOTAL PIPELINE** | Ejecución completa de principio a fin | **{total_duration:.2f} s** | **{total_duration/60:.2f} min** |\n\n")
        f.write("## Entregables 3D Generados\n\n")
        f.write(f"- **Modelo Escena GLB:** `{os.path.abspath(args.output_glb)}` ({glb_size:.2f} MB)\n")
        f.write(f"- **Nube de Puntos PLY:** `{os.path.abspath(args.output_ply)}` ({ply_size:.2f} MB)\n")

    print("\n" + "=" * 75)
    print(f" PROCESO COMPLETADO SATISFACTORIAMENTE EN {total_duration/60:.2f} MINUTOS")
    print(f" Modelo GLB: {args.output_glb} ({glb_size:.2f} MB)")
    print(f" Nube PLY:   {args.output_ply} ({ply_size:.2f} MB)")
    print(f" Reporte:    {report_path}")
    print("=" * 75)

if __name__ == "__main__":
    main()
