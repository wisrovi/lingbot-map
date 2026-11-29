import os
import torch
import numpy as np
import trimesh
import cv2
from tqdm import tqdm
from demo import postprocess, prepare_for_visualization
from lingbot_map.utils.geometry import depth_to_world_coords_points
from lingbot_map.vis.glb_export import integrate_camera_into_scene, apply_scene_alignment
import matplotlib

output_dir = "/home/wisrovi/Documents/lingbot-map/example/output"
ckpt_path = os.path.join(output_dir, "checkpoints/predictions_raw.pt")

print(f"Cargando predicciones completas desde: {ckpt_path}...")
predictions = torch.load(ckpt_path, map_location="cpu")
images = predictions.pop("images")

print("Postprocesando matrices SE(3) y desproyeccion de profundidad...")
predictions, images_cpu = postprocess(predictions, images.cpu())
pred_vis = prepare_for_visualization(predictions, images_cpu)

depth_all = pred_vis["depth"]
depth_conf_all = pred_vis["depth_conf"]
extrinsic_all = pred_vis["extrinsic"]
intrinsic_all = pred_vis["intrinsic"]
images_all = pred_vis["images"]

total_frames = len(extrinsic_all)
print(f"Total fotogramas disponibles en checkpoint: {total_frames}")

# Umbral de confianza
conf_thresh = np.percentile(depth_conf_all.reshape(-1), 40.0)

all_vertices = []
all_colors = []
step = 2

# Desproyectar los 371 fotogramas de la vuelta completa
for i in tqdm(range(total_frames), desc="Desproyectando los 371 frames"):
    frame_depth = depth_all[i, ..., 0]
    frame_conf = depth_conf_all[i]
    frame_ext = extrinsic_all[i]
    frame_int = intrinsic_all[i]
    frame_img = images_all[i]

    rgb = np.transpose(frame_img, (1, 2, 0))
    rgb_u8 = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)

    valid = (frame_conf >= conf_thresh) & (frame_conf > 1e-5)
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

print(f"\n--> Puntos totales acumulados: {len(vertices_3d):,} (vuelta 360 completa)")

# 1. Guardar PLY denso completo
ply_full = os.path.join(output_dir, "scene_full.ply")
pc = trimesh.PointCloud(vertices=vertices_3d, colors=colors_rgb)
pc.export(ply_full)
print(f"--> Guardado PLY completo con color RGB: {ply_full} ({os.path.getsize(ply_full)/1e6:.1f} MB)")

# 2. Generar GLB para Blender con esferitas PBR y color por vertice
print("\nGenerando GLB con material PBR para Blender...")
sub_count = min(350000, len(vertices_3d))
idx = np.random.choice(len(vertices_3d), sub_count, replace=False)
v_sub = vertices_3d[idx]
c_sub = colors_rgb[idx]

sphere = trimesh.creation.icosphere(subdivisions=1, radius=0.007)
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

# Camaras
extrinsics_matrices = np.zeros((total_frames, 4, 4), dtype=np.float64)
extrinsics_matrices[:, :3, :4] = extrinsic_all
extrinsics_matrices[:, 3, 3] = 1.0
colormap = matplotlib.colormaps.get_cmap("gist_rainbow")
cam_step = max(1, total_frames // 100)
lo = np.percentile(vertices_3d, 5, axis=0)
hi = np.percentile(vertices_3d, 95, axis=0)
scene_scale = float(max(np.linalg.norm(hi - lo), 0.1))

for idx_c in range(0, total_frames, cam_step):
    w2c = extrinsics_matrices[idx_c]
    c2w = np.linalg.inv(w2c)
    rgba = colormap(idx_c / total_frames)
    color = tuple(int(255 * x) for x in rgba[:3])
    integrate_camera_into_scene(scene, c2w, color, scene_scale)

scene = apply_scene_alignment(scene, extrinsics_matrices)
glb_path = os.path.join(output_dir, "scene_blender.glb")
scene.export(glb_path)
print(f"--> Guardado GLB de alta fidelidad para Blender: {glb_path} ({os.path.getsize(glb_path)/1e6:.1f} MB)")
