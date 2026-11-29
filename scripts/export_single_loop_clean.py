#!/usr/bin/env python3
"""
scripts/export_single_loop_clean.py

Exporta una reconstrucción limpia y nítida de la Vuelta 1 (frames 0 a 370),
eliminando por completo el efecto fantasma (coches duplicados) y la deriva de escala.
Genera:
  - car_single_loop_clean.ply
  - car_single_loop_clean.glb (para Blender)
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
import cv2
import numpy as np
import torch
import trimesh
import onnxruntime
import matplotlib
from tqdm import tqdm

from demo import postprocess, prepare_for_visualization
from lingbot_map.utils.geometry import depth_to_world_coords_points
from lingbot_map.vis.glb_export import integrate_camera_into_scene, apply_scene_alignment, run_skyseg

def main():
    print("=" * 70)
    print(" EXTRACCIÓN Y RECONSTRUCCIÓN LIMPIA: VUELTA 1 (360° ÚNICO)")
    print("=" * 70)

    ckpt_path = "checkpoints_reconstruction/completed_predictions.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu")
    images = ckpt.pop("images")

    predictions, images_cpu = postprocess(ckpt, images)
    pred_vis = prepare_for_visualization(predictions, images_cpu)

    # Filtrar estrictamente la Vuelta 1: fotogramas 0 a 370 (donde se cierra el bucle con dist 0.15m)
    end_frame = 370
    depth_all = pred_vis["depth"][:end_frame]
    depth_conf_all = pred_vis["depth_conf"][:end_frame]
    extrinsic_all = pred_vis["extrinsic"][:end_frame]
    intrinsic_all = pred_vis["intrinsic"][:end_frame]
    images_all = pred_vis["images"][:end_frame]

    num_frames = depth_all.shape[0]
    print(f"Fotogramas seleccionados para Vuelta 1: {num_frames}")

    # skyseg ONNX
    sess = onnxruntime.InferenceSession("skyseg.onnx", providers=["CPUExecutionProvider"])
    conf_threshold = np.percentile(depth_conf_all.reshape(-1), 50.0)

    all_filtered_vertices = []
    all_filtered_colors = []

    step = 2
    for i in tqdm(range(num_frames), desc="Desproyección Vuelta 1"):
        frame_depth = depth_all[i, ..., 0]
        frame_conf = depth_conf_all[i]
        frame_ext = extrinsic_all[i]
        frame_int = intrinsic_all[i]
        frame_img = images_all[i]

        rgb = np.transpose(frame_img, (1, 2, 0))
        rgb_u8 = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)

        bgr_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        raw_sky_mask = run_skyseg(sess, (320, 320), bgr_u8)
        sky_resized = cv2.resize(raw_sky_mask, (518, 518), interpolation=cv2.INTER_LINEAR)
        is_not_sky = (sky_resized < 64)

        valid_mask = (frame_conf >= conf_threshold) & (frame_conf > 1e-5) & is_not_sky
        grid_mask = np.zeros_like(valid_mask)
        grid_mask[::step, ::step] = True
        final_mask = valid_mask & grid_mask

        if not np.any(final_mask):
            continue

        cur_pts, _, _ = depth_to_world_coords_points(frame_depth, frame_ext, frame_int)
        all_filtered_vertices.append(cur_pts[final_mask])
        all_filtered_colors.append(rgb_u8[final_mask])

    vertices_3d = np.concatenate(all_filtered_vertices, axis=0).astype(np.float32)
    colors_rgb = np.concatenate(all_filtered_colors, axis=0).astype(np.uint8)
    print(f"Total puntos limpios Vuelta 1: {len(vertices_3d):,}")

    # Guardar PLY limpio
    pc = trimesh.PointCloud(vertices=vertices_3d, colors=colors_rgb)
    out_ply = "car_single_loop_clean.ply"
    pc.export(out_ply)
    print(f"Guardado: {out_ply} ({os.path.getsize(out_ply)/(1024*1024):.1f} MB)")

    # Guardar versión GLB para Blender con esferitas de radio óptimo
    idx = np.random.choice(len(vertices_3d), min(120000, len(vertices_3d)), replace=False)
    v_sub = vertices_3d[idx]
    c_sub = colors_rgb[idx]

    radius = 0.005 # 5mm
    sphere = trimesh.creation.icosphere(subdivisions=1, radius=radius)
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
    out_glb = "car_single_loop_clean.glb"
    mesh.export(out_glb)
    print(f"Guardado: {out_glb} ({os.path.getsize(out_glb)/(1024*1024):.1f} MB)")

if __name__ == "__main__":
    main()
