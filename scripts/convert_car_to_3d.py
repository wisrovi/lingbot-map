"""
Script para convertir el vídeo del coche a escena/modelo 3D (GLB y PLY)
usando LingBot-Map con segmentación de cielo y manejo de VRAM ajustado.
"""

import os
import sys
import time
import argparse
import numpy as np
import torch
import cv2

# Asegurar importación de lingbot_map y demo
sys.path.insert(0, os.path.abspath("."))
from demo import load_images, load_model, postprocess, prepare_for_visualization
from lingbot_map.vis.glb_export import predictions_to_glb

def main():
    parser = argparse.ArgumentParser(description="Convert car video to 3D Scene")
    parser.add_argument("--video_path", type=str, default="example/car/william.mp4")
    parser.add_argument("--model_path", type=str, default="lingbot-map.pt")
    parser.add_argument("--fps", type=float, default=6.0)
    parser.add_argument("--first_k", type=int, default=150, help="Number of frames to process (None for all)")
    parser.add_argument("--image_size", type=int, default=518)
    parser.add_argument("--patch_size", type=int, default=14)
    parser.add_argument("--enable_3d_rope", action="store_true", default=True)
    parser.add_argument("--max_frame_num", type=int, default=320)
    parser.add_argument("--kv_cache_sliding_window", type=int, default=None)
    parser.add_argument("--num_scale_frames", type=int, default=16)
    parser.add_argument("--keyframe_interval", type=int, default=2)
    parser.add_argument("--camera_num_iterations", type=int, default=1)
    parser.add_argument("--use_sdpa", action="store_true", default=True)
    parser.add_argument("--mode", type=str, default="streaming", choices=["streaming", "windowed"])
    parser.add_argument("--window_size", type=int, default=128)
    parser.add_argument("--overlap_size", type=int, default=16)
    parser.add_argument("--overlap_keyframes", type=int, default=16)
    parser.add_argument("--mask_sky", action="store_true", default=True)
    parser.add_argument("--sky_model", type=str, default="skyseg.onnx")
    parser.add_argument("--output_glb", type=str, default="car_reconstruction.glb")
    parser.add_argument("--output_ply", type=str, default="car_reconstruction.ply")
    parser.add_argument("--conf_thresh", type=float, default=15.0)

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo de ejecución: {device}")

    # Configuración de memoria PyTorch
    if torch.cuda.is_available():
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        torch.cuda.empty_cache()

    # 1. Cargar fotogramas
    print(f"\n[1/4] Extrayendo y preprocesando fotogramas de {args.video_path}...")
    t0 = time.time()
    images, paths, resolved_folder = load_images(
        image_folder=None,
        video_path=args.video_path,
        fps=args.fps,
        first_k=args.first_k,
        image_size=args.image_size,
        patch_size=args.patch_size,
        rotate_clockwise_90=False,
    )
    print(f"  {images.shape[0]} fotogramas cargados en {time.time() - t0:.2f}s (Shape: {tuple(images.shape)})")

    # 2. Cargar modelo GCT
    print(f"\n[2/4] Cargando modelo LingBot-Map ({args.model_path})...")
    t0 = time.time()
    # Usamos float16 para GTX 1650 Ti (Turing compute 7.5)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    model = load_model(args, device="cpu")
    if dtype != torch.float32:
        model = model.to(dtype=dtype)
    model = model.to(device)
    print(f"  Modelo listo en GPU ({dtype}) en {time.time() - t0:.2f}s")
    if torch.cuda.is_available():
        print(f"  VRAM asignada: {torch.cuda.memory_allocated()/1e9:.2f} GB / {torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB")

    # 3. Inferencia causal streaming
    print(f"\n[3/4] Ejecutando odometría y reconstrucción 3D (modo: {args.mode})...")
    images_gpu = images.to(device)
    t0 = time.time()

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
        if args.mode == "streaming":
            predictions = model.inference_streaming(
                images_gpu,
                num_scale_frames=args.num_scale_frames,
                keyframe_interval=args.keyframe_interval,
                output_device=torch.device("cpu"),
            )
        else:
            predictions = model.inference_windowed(
                images_gpu,
                window_size=args.window_size,
                overlap_size=args.overlap_size,
                overlap_keyframes=args.overlap_keyframes,
                num_scale_frames=args.num_scale_frames,
                keyframe_interval=args.keyframe_interval,
                output_device=torch.device("cpu"),
            )

    print(f"  Inferencia completada en {time.time() - t0:.2f}s")
    if torch.cuda.is_available():
        print(f"  Pico VRAM inferencia: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")

    # Liberar memoria de GPU
    del images_gpu, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Post-proceso
    predictions, images_cpu = postprocess(predictions, images)
    pred_vis = prepare_for_visualization(predictions, images_cpu)

    # 4. Exportar a GLB y PLY
    print(f"\n[4/4] Construyendo escena 3D y exportando...")
    t0 = time.time()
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

    print(f"  Guardando archivo GLB en: {args.output_glb}...")
    scene_3d.export(args.output_glb)
    glb_size = os.path.getsize(args.output_glb) / (1024 * 1024)
    print(f"  GLB exportado ({glb_size:.2f} MB)")

    # Exportar también a PLY
    try:
        import trimesh
        print(f"  Guardando archivo PLY en: {args.output_ply}...")
        point_geometries = [g for g in scene_3d.geometry.values() if isinstance(g, trimesh.PointCloud)]
        if point_geometries:
            merged_cloud = trimesh.util.concatenate(point_geometries)
            merged_cloud.export(args.output_ply)
        else:
            merged_mesh = trimesh.util.concatenate(list(scene_3d.geometry.values()))
            merged_mesh.export(args.output_ply)
        ply_size = os.path.getsize(args.output_ply) / (1024 * 1024)
        print(f"  PLY exportado ({ply_size:.2f} MB)")
    except Exception as e:
        print(f"  Aviso exportando PLY: {e}")

    print(f"\n¡Reconstrucción 3D finalizada con éxito en {time.time() - t0:.2f}s!")
    print(f"Archivos 3D generados:")
    print(f"  - GLB: {os.path.abspath(args.output_glb)}")
    print(f"  - PLY: {os.path.abspath(args.output_ply)}")

if __name__ == "__main__":
    main()
