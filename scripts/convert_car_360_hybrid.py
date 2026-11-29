"""
Script de reconstrucción 3D de alta precisión para el vídeo del coche (William)
con arquitectura híbrida GPU-CPU para LingBot-Map.

Escenario del vídeo:
- Inspección peatonal a pie: 2 vueltas completas en 360 grados alrededor del coche.
- Grabación de techo / ángulos superiores.
- Apertura de puerta final y escaneo del interior del habitáculo.
"""

import os
import sys

# Activar expandable_segments antes de importar torch para evitar fragmentación
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import time
import argparse
import numpy as np
import torch
import cv2

sys.path.insert(0, os.path.abspath("."))
from demo import load_images, load_model, postprocess, prepare_for_visualization
from lingbot_map.vis.glb_export import predictions_to_glb

def main():
    parser = argparse.ArgumentParser(description="Hybrid 3D Reconstruction for Car 360 Scan")
    parser.add_argument("--video_path", type=str, default="example/car/william.mp4")
    parser.add_argument("--model_path", type=str, default="lingbot-map.pt")
    parser.add_argument("--fps", type=float, default=10.0, help="10 FPS da 1745 frames para 2 vueltas 360 + techo + interior")
    parser.add_argument("--first_k", type=int, default=None, help="None para procesar todo el recorrido")
    parser.add_argument("--image_size", type=int, default=518)
    parser.add_argument("--patch_size", type=int, default=14)
    parser.add_argument("--enable_3d_rope", action="store_true", default=True)
    parser.add_argument("--max_frame_num", type=int, default=320)
    parser.add_argument("--kv_cache_sliding_window", type=int, default=None)
    parser.add_argument("--num_scale_frames", type=int, default=4)
    parser.add_argument("--keyframe_interval", type=int, default=2)
    parser.add_argument("--camera_num_iterations", type=int, default=1)
    parser.add_argument("--use_sdpa", action="store_true", default=True)
    parser.add_argument("--mode", type=str, default="streaming")
    parser.add_argument("--mask_sky", action="store_true", default=True)
    parser.add_argument("--sky_model", type=str, default="skyseg.onnx")
    parser.add_argument("--output_glb", type=str, default="car_360_scene.glb")
    parser.add_argument("--output_ply", type=str, default="car_360_scene.ply")
    parser.add_argument("--conf_thresh", type=float, default=15.0)

    args = parser.parse_args()

    timings = {}
    total_start_time = time.time()

    print("=" * 70)
    print(" INICIO DE RECONSTRUCCIÓN 3D: LINGBOT-MAP (ESCENARIO COCHE 360° + INTERIOR)")
    print(f" Vídeo: {args.video_path}")
    print(f" FPS objetivo: {args.fps}")
    print(f" Dispositivo principal: CUDA (GTX 1650 Ti) con Heads en CPU (Híbrido)")
    print("=" * 70)

    # 1. Extracción de fotogramas
    t0 = time.time()
    print("\n[1/5] Extrayendo y normalizando fotogramas del vídeo...")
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
    print(f"  --> {num_frames} fotogramas extraídos en {timings['1_video_extraction']:.2f}s")
    print(f"  --> Dimensiones del tensor: {tuple(images.shape)}")

    # 2. Carga del modelo en modo Híbrido
    t0 = time.time()
    print("\n[2/5] Cargando modelo LingBot-Map en modo Híbrido...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    model = load_model(args, device="cpu")
    # Tronco Transformer a GPU en FP16
    model.aggregator = model.aggregator.to(dtype=dtype, device=device)
    # Cabezales en CPU para respetar el límite de 4GB de VRAM
    model.camera_head = model.camera_head.to(device="cpu")
    model.depth_head = model.depth_head.to(device="cpu")

    # Hook híbrido para pasar tokens de GPU a CPU
    old_agg_forward = model._aggregate_features
    def hybrid_aggregate(imgs, **kwargs):
        imgs_cuda = imgs.to(device=device, dtype=dtype)
        tokens_list, patch_idx = old_agg_forward(imgs_cuda, **kwargs)
        tokens_cpu = [t.to("cpu", dtype=torch.float32) for t in tokens_list]
        return tokens_cpu, patch_idx

    model._aggregate_features = hybrid_aggregate

    timings["2_model_loading"] = time.time() - t0
    print(f"  --> Modelo cargado y configurado en {timings['2_model_loading']:.2f}s")
    if torch.cuda.is_available():
        print(f"  --> VRAM inicial asignada: {torch.cuda.memory_allocated()/1e9:.2f} GB / {torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB")

    # 3. Inferencia de odometría y reconstrucción 3D
    t0 = time.time()
    print(f"\n[3/5] Ejecutando odometría visual densa y predicción geométrica ({num_frames} frames)...")
    print("      (Este paso procesará las 2 vueltas 360°, el techo y el interior)")

    with torch.no_grad():
        predictions = model.inference_streaming(
            images,
            num_scale_frames=args.num_scale_frames,
            keyframe_interval=args.keyframe_interval,
            output_device=torch.device("cpu"),
        )

    timings["3_inference_streaming"] = time.time() - t0
    print(f"  --> Inferencia streaming finalizada en {timings['3_inference_streaming']:.2f}s ({timings['3_inference_streaming']/60:.2f} min)")
    print(f"  --> Velocidad media: {num_frames / timings['3_inference_streaming']:.2f} FPS ({timings['3_inference_streaming']/num_frames:.2f} s/frame)")
    if torch.cuda.is_available():
        print(f"  --> Pico VRAM utilizado: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")

    # Liberar modelo y GPU
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Post-procesamiento y filtrado
    t0 = time.time()
    print("\n[4/5] Realizando post-procesamiento de predicciones...")
    predictions, images_cpu = postprocess(predictions, images)
    pred_vis = prepare_for_visualization(predictions, images_cpu)
    timings["4_postprocessing"] = time.time() - t0
    print(f"  --> Post-proceso completado en {timings['4_postprocessing']:.2f}s")

    # 5. Segmentación de cielo y exportación 3D
    t0 = time.time()
    print("\n[5/5] Segmentando cielo (skyseg.onnx) y ensamblando escena 3D...")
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
    total_duration = time.time() - total_start_time
    timings["total_pipeline_time"] = total_duration

    # Generar reporte técnico guardado en disco
    report_path = "REPORTE_RECONSTRUCCION_3D.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Reporte Técnico de Reconstrucción 3D - LingBot-Map\n\n")
        f.write(f"- **Vídeo de entrada:** `{args.video_path}`\n")
        f.write(f"- **Tipo de recorrido:** 2 Vueltas 360° exteriores + Techo + Entrada interior al habitáculo\n")
        f.write(f"- **Total de fotogramas procesados:** {num_frames} frames (a {args.fps} FPS)\n")
        f.write(f"- **Resolución espacial de trabajo:** {args.image_size}x{args.image_size}\n")
        f.write(f"- **Arquitectura:** Híbrida GPU (CUDA FP16 Aggregator) + CPU (Heads)\n\n")
        f.write("## Desglose Cronológico de Tiempos\n\n")
        f.write(f"| Fase | Descripción | Tiempo (segundos) | Tiempo (minutos) |\n")
        f.write(f"|---|---|---|---|\n")
        f.write(f"| **1. Extracción de Vídeo** | Decodificación y resizing OpenCV | {timings['1_video_extraction']:.2f} s | {timings['1_video_extraction']/60:.2f} min |\n")
        f.write(f"| **2. Carga del Modelo** | Inicialización híbrida GCT y asignación VRAM | {timings['2_model_loading']:.2f} s | {timings['2_model_loading']/60:.2f} min |\n")
        f.write(f"| **3. Inferencia Causal** | Odometría visual streaming SE(3) y profundidad | {timings['3_inference_streaming']:.2f} s | {timings['3_inference_streaming']/60:.2f} min |\n")
        f.write(f"| **4. Post-procesamiento** | Alineación de coordenadas y filtrado | {timings['4_postprocessing']:.2f} s | {timings['4_postprocessing']/60:.2f} min |\n")
        f.write(f"| **5. Segmentación & Export** | Máscara de cielo ONNX y generación GLB/PLY | {timings['5_export_3d']:.2f} s | {timings['5_export_3d']/60:.2f} min |\n")
        f.write(f"| **TOTAL PIPELINE** | Proceso completo de principio a fin | **{total_duration:.2f} s** | **{total_duration/60:.2f} min** |\n\n")
        f.write("## Archivos 3D Generados\n\n")
        f.write(f"- **Modelo de Escena Completa (GLB):** `{os.path.abspath(args.output_glb)}` ({glb_size:.2f} MB)\n")
        f.write(f"- **Nube de Puntos Densa (PLY):** `{os.path.abspath(args.output_ply)}` ({ply_size:.2f} MB)\n")

    print("\n" + "=" * 70)
    print(f" PROCESO COMPLETADO EXITOSAMENTE EN {total_duration/60:.2f} MINUTOS")
    print(f" Archivo GLB: {args.output_glb} ({glb_size:.2f} MB)")
    print(f" Archivo PLY: {args.output_ply} ({ply_size:.2f} MB)")
    print(f" Reporte generado: {report_path}")
    print("=" * 70)

if __name__ == "__main__":
    main()
