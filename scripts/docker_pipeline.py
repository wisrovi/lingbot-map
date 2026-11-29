#!/usr/bin/env python3
"""
scripts/docker_pipeline.py

Pipeline de inferencia acelerado para contenedor Docker de LingBot-Map.
Optimizado para GPUs NVIDIA modernas (L4, A100, RTX) o fallback multinúcleo.
Entrada: /input/<video o imagenes>
Salida:  /output/
"""

import os
import sys
import glob
import time
import argparse
import numpy as np
import torch
import cv2
import trimesh
import onnxruntime
from tqdm import tqdm

from demo import (
    load_model,
    load_images,
    postprocess,
    prepare_for_visualization
)
from lingbot_map.utils.geometry import depth_to_world_coords_points
from lingbot_map.vis.glb_export import run_skyseg, integrate_camera_into_scene, apply_scene_alignment
import matplotlib


def parse_args():
    parser = argparse.ArgumentParser(description="LingBot-Map Docker Production Pipeline")
    parser.add_argument("--input", type=str, default="/input", help="Directorio o archivo de entrada")
    parser.add_argument("--output", type=str, default="/output", help="Directorio de salida montado")
    parser.add_argument("--fps", type=float, default=6.0, help="Tasa de muestreo de vídeo")
    parser.add_argument("--image_size", type=int, default=518, help="Resolución de inferencia (518x518)")
    parser.add_argument("--window_size", type=int, default=16, help="Tamaño de ventana causal")
    parser.add_argument("--patch_size", type=int, default=14, help="Patch size (14)")
    parser.add_argument("--enable_3d_rope", action="store_true", default=True)
    parser.add_argument("--max_frame_num", type=int, default=1024)
    parser.add_argument("--num_scale_frames", type=int, default=8)
    parser.add_argument("--camera_num_iterations", type=int, default=4)
    parser.add_argument("--use_sdpa", action="store_true", default=True)
    parser.add_argument("--overlap_keyframes", type=int, default=4, help="Solape entre ventanas")
    parser.add_argument("--keyframe_interval", type=int, default=2, help="Intervalo de keyframes")
    parser.add_argument("--model_path", type=str, default="/app/lingbot-map.pt", help="Ruta al modelo unificado")
    parser.add_argument("--sky_model", type=str, default="/app/skyseg.onnx", help="Modelo ONNX de cielo")
    parser.add_argument("--mask_sky", action="store_true", default=True, help="Filtrar cielo automáticamente con ONNX")
    parser.add_argument("--no_mask_sky", action="store_false", dest="mask_sky", help="Desactivar filtro de cielo")
    parser.add_argument("--keyframes_only_points", action="store_true", default=False, help="Desproyectar puntos 3D solo en fotogramas clave para aligerar la nube")
    parser.add_argument("--keyframe_step", type=int, default=2, help="Paso de muestreo de keyframes si keyframes_only_points está activo")
    parser.add_argument("--use_gpu", action="store_true", default=True, help="Acelerar con CUDA")
    parser.add_argument("--single_loop_only", action="store_true", default=False, help="Filtrar automáticamente solo la primera vuelta para evitar efecto fantasma")
    return parser.parse_args()


def find_input_file(input_dir):
    if os.path.isfile(input_dir):
        return input_dir
    video_exts = ("*.mp4", "*.mkv", "*.avi", "*.mov", "*.MP4", "*.MOV")
    for ext in video_exts:
        matches = glob.glob(os.path.join(input_dir, ext))
        if matches:
            return matches[0]
    return input_dir


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)
    checkpoints_dir = os.path.join(args.output, "checkpoints")
    os.makedirs(checkpoints_dir, exist_ok=True)

    print("=" * 75)
    print(" LINGBOT-MAP DOCKER ACCELERATED PIPELINE")
    print(f" PyTorch: {torch.__version__} | CUDA Disponible: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f" GPUs detectadas: {torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}")
    print(f" Input:  {args.input}")
    print(f" Output: {args.output}")
    print("=" * 75)

    input_path = find_input_file(args.input)
    print(f"\n[1/5] Extrayendo fotogramas de: {input_path} a {args.fps} FPS...")
    images, _, _ = load_images(
        image_folder=input_path if os.path.isdir(input_path) else None,
        video_path=input_path if os.path.isfile(input_path) else None,
        fps=args.fps,
        image_size=args.image_size,
    )
    num_frames = images.shape[0] if images.ndim == 4 else images.shape[1]
    print(f"  --> {num_frames} fotogramas cargados (Shape: {images.shape})")

    # Guardar fotogramas procesados para inspección del usuario
    frames_dir = os.path.join(args.output, "extracted_frames")
    os.makedirs(frames_dir, exist_ok=True)
    np.save(os.path.join(args.output, "input_images_tensor.npy"), images.cpu().numpy())

    # Cargar modelo
    print(f"\n[2/5] Cargando modelo LingBot-Map desde {args.model_path}...")
    device = torch.device("cuda" if torch.cuda.is_available() and args.use_gpu else "cpu")
    args.mode = "windowed"
    args.use_sdpa = True
    args.compile = False
    args.kv_cache_sliding_window = None
    model = load_model(args, device=device)

    # Inferencia por ventanas
    print(f"\n[3/5] Ejecutando odometría y reconstrucción por ventanas en {device}...")
    t0 = time.time()
    images_dev = images.to(device)
    if images_dev.ndim == 4:
        images_dev = images_dev.unsqueeze(0)
    with torch.no_grad():
        predictions = model.inference_windowed(
            images=images_dev,
            window_size=args.window_size,
            overlap_keyframes=args.overlap_keyframes,
            keyframe_interval=args.keyframe_interval,
            output_device=torch.device("cpu"),
        )
    t_inf = time.time() - t0
    print(f"  --> Inferencia completada en {t_inf/60:.2f} min ({t_inf:.2f} s)")

    # Guardar predicciones en output
    ckpt_save = os.path.join(checkpoints_dir, "predictions_raw.pt")
    predictions["images"] = images.cpu()
    torch.save(predictions, ckpt_save)
    print(f"  --> Checkpoint guardado en: {ckpt_save}")

    # Post-procesamiento
    print("\n[4/5] Post-procesando matrices SE(3) y desproyección de profundidad...")
    predictions, images_cpu = postprocess(predictions, images.cpu())
    pred_vis = prepare_for_visualization(predictions, images_cpu)

    depth_all = pred_vis["depth"]
    depth_conf_all = pred_vis["depth_conf"]
    extrinsic_all = pred_vis["extrinsic"]
    intrinsic_all = pred_vis["intrinsic"]
    images_all = pred_vis["images"]

    # Exportar datos numéricos para análisis forense
    np.save(os.path.join(args.output, "camera_extrinsics.npy"), extrinsic_all)
    np.save(os.path.join(args.output, "camera_intrinsics.npy"), intrinsic_all)

    # Segmentación de cielo ONNX
    print(f"\n[5/5] Filtrado semántico de cielo y generación de entregables 3D...")
    sess = None
    if args.mask_sky and os.path.exists(args.sky_model):
        sess = onnxruntime.InferenceSession(args.sky_model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        print("  --> Sky Masking activado (skyseg.onnx)")

    conf_thresh = np.percentile(depth_conf_all.reshape(-1), 50.0)

    # Filtrar puntos
    all_vertices = []
    all_colors = []
    step = 2

    frame_indices = range(0, num_frames, args.keyframe_step) if args.keyframes_only_points else range(num_frames)
    desc_str = "Desproyección (keyframes)" if args.keyframes_only_points else "Desproyección completa"
    for i in tqdm(frame_indices, desc=desc_str):
        frame_depth = depth_all[i, ..., 0]
        frame_conf = depth_conf_all[i]
        frame_ext = extrinsic_all[i]
        frame_int = intrinsic_all[i]
        frame_img = images_all[i]

        rgb = np.transpose(frame_img, (1, 2, 0))
        rgb_u8 = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)

        if sess is not None:
            bgr_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
            raw_sky = run_skyseg(sess, (320, 320), bgr_u8)
            sky_res = cv2.resize(raw_sky, (args.image_size, args.image_size), interpolation=cv2.INTER_LINEAR)
            not_sky = (sky_res < 64)
        else:
            not_sky = np.ones((args.image_size, args.image_size), dtype=bool)

        valid = (frame_conf >= conf_thresh) & (frame_conf > 1e-5) & not_sky
        grid = np.zeros_like(valid)
        grid[::step, ::step] = True
        mask = valid & grid

        if not np.any(mask):
            continue

        cur_pts, _, _ = depth_to_world_coords_points(frame_depth, frame_ext, frame_int)
        all_vertices.append(cur_pts[mask])
        all_colors.append(rgb_u8[mask])

    vertices_3d = np.concatenate(all_vertices, axis=0).astype(np.float32)
    colors_rgb = np.concatenate(all_colors, axis=0).astype(np.uint8)

    # Exportar PLY completo
    ply_full_path = os.path.join(args.output, "scene_full.ply")
    pc_full = trimesh.PointCloud(vertices=vertices_3d, colors=colors_rgb)
    pc_full.export(ply_full_path)
    print(f"  --> Guardado PLY completo: {ply_full_path} ({len(vertices_3d):,} puntos)")

    # Exportar GLB para Blender con esferitas
    sub_count = min(150000, len(vertices_3d))
    idx = np.random.choice(len(vertices_3d), sub_count, replace=False)
    v_sub = vertices_3d[idx]
    c_sub = colors_rgb[idx]

    sphere = trimesh.creation.icosphere(subdivisions=1, radius=0.005)
    nv, nf = len(sphere.vertices), len(sphere.faces)
    av = np.empty((len(v_sub) * nv, 3), dtype=np.float32)
    af = np.empty((len(v_sub) * nf, 3), dtype=np.int64)
    ac = np.empty((len(v_sub) * nf, 4), dtype=np.uint8)

    for i, (pt, col) in enumerate(zip(v_sub, c_sub)):
        vo, fo = i * nv, i * nf
        av[vo:vo+nv] = sphere.vertices + pt
        af[fo:fo+nf] = sphere.faces + vo
        ac[fo:fo+nf] = np.append(col, 255)

    mesh = trimesh.Trimesh(vertices=av, faces=af)
    mesh.visual.face_colors = ac

    scene = trimesh.Scene()
    scene.add_geometry(mesh)

    # Agregar cámaras
    extrinsics_matrices = np.zeros((len(extrinsic_all), 4, 4), dtype=np.float64)
    extrinsics_matrices[:, :3, :4] = extrinsic_all
    extrinsics_matrices[:, 3, 3] = 1.0
    colormap = matplotlib.colormaps.get_cmap("gist_rainbow")
    cam_step = max(1, len(extrinsic_all) // 100)
    lo = np.percentile(vertices_3d, 5, axis=0)
    hi = np.percentile(vertices_3d, 95, axis=0)
    scene_scale = float(max(np.linalg.norm(hi - lo), 0.1))

    for idx_c in range(0, len(extrinsic_all), cam_step):
        w2c = extrinsics_matrices[idx_c]
        c2w = np.linalg.inv(w2c)
        rgba = colormap(idx_c / num_frames)
        color = tuple(int(255 * x) for x in rgba[:3])
        integrate_camera_into_scene(scene, c2w, color, scene_scale)

    scene = apply_scene_alignment(scene, extrinsics_matrices)
    glb_path = os.path.join(args.output, "scene_blender.glb")
    scene.export(glb_path)
    print(f"  --> Guardado GLB para Blender: {glb_path}")

    print("\n" + "=" * 75)
    print(f" PROCESO COMPLETADO EXITOSAMENTE. TODOS LOS ARCHIVOS EN: {args.output}")
    print("=" * 75)

if __name__ == "__main__":
    main()
