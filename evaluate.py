"""
Module: evaluate.py
Description: Standalone evaluation script testing the CoordPose model accuracy (ADD/ADD-S).
"""

import os
import cv2
import torch
import numpy as np
import open3d as o3d

# Import custom modules
from dataset import DenseFusionDataset
from model import PoseNet
from metrics import get_3d_bbox_corners, recover_translation_from_camera, compute_metrics
from visualization import visualize_pose_result

def main():
    # ================= 1. CONFIGURATION =================
    TEST_DIR = "dataset/lm_test_all/test" # UPDATE THIS PATH
    OBJ_MODEL_PATH = "dataset/lm_models/models_eval/obj_000015.ply" # UPDATE THIS PATH
    WEIGHTS_PATH = "weights/PoseNet_model_15.pth" # UPDATE THIS PATH
    
    OBJ_INDEX_STR = "000015"
    IS_SYMMETRIC = int(OBJ_INDEX_STR) in [8, 9]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Initializing Evaluation on {device}...")

    # NOTE: You must use the exact mean and std printed during your training phase
    mean_t_global = torch.tensor([[0.0, 0.0, 0.6439]]).to(device)
    std_t_global  = torch.tensor([[0.05, 0.05, 0.2022]]).to(device)

    # LineMOD Camera Intrinsic Matrix
    fx, fy = 572.4114, 573.2209
    cx, cy = 325.2611, 242.0489
    camera_matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

    # ================= 2. DATA PREPARATION =================
    test_dataset = DenseFusionDataset(TEST_DIR, scene_id=OBJ_INDEX_STR, transform=None)
    
    model = PoseNet().to(device)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
    model.eval()

    # Load 3D Object Mesh for ADD calculation
    object_mesh = o3d.io.read_triangle_mesh(OBJ_MODEL_PATH)
    vertices_np = np.asarray(object_mesh.vertices) / 1000.0  
    if len(vertices_np) > 1000:
        indices = np.random.choice(len(vertices_np), 1000, replace=False)
        vertices_np = vertices_np[indices]
    
    vertices_tensor = torch.tensor(vertices_np, dtype=torch.float32, device=device)
    bbox_corners_3d = get_3d_bbox_corners(np.asarray(object_mesh.vertices) / 1000.0)

    object_diameter = np.max(np.linalg.norm(vertices_np[:, None] - vertices_np[None, :], axis=-1))
    threshold = 0.1 * object_diameter
    print(f"📏 Object Diameter: {object_diameter:.4f} m | 10% Threshold: {threshold:.4f} m")

    # ================= 3. INFERENCE LOOP =================
    scores = []
    correct_preds = 0
    vis_count = 0
    NUM_VISUALIZE = 3

    print("⏳ Starting Independent Inference (Bypassing YOLO)...")
    with torch.no_grad():
        for i in range(len(test_dataset)):
            # Fallback handling inside dataset might return None
            data = test_dataset[i]
            if data is None: continue
            
            rgb_tensor, depth_tensor, mask_tensor, gt_pose = data
            
            # Prepare inputs
            rgb_batch = rgb_tensor.unsqueeze(0).to(device)
            depth_batch = depth_tensor.unsqueeze(0).to(device)
            mask_batch = mask_tensor.unsqueeze(0).to(device)
            
            gt_quat = gt_pose[:4].to(device)
            gt_trans = gt_pose[4:].to(device)
            
            # Forward pass
            pred_pose, _ = model(rgb_batch, depth_batch, mask_batch)
            pred_quat = pred_pose[0, :4]
            pred_trans_norm = pred_pose[0, 4:]
            
            # Denormalize Z translation
            pred_trans = pred_trans_norm * std_t_global[0] + mean_t_global[0]
            pred_tz = pred_trans[2].item()
            
            # Mathematical Recovery of X, Y using Camera Intrinsics
            tx_rec, ty_rec = recover_translation_from_camera(mask_batch[0].squeeze(), pred_tz)
            pred_trans_final = torch.tensor([tx_rec, ty_rec, pred_tz], device=device)

            # Evaluate (ADD / ADD-S)
            score = compute_metrics(pred_quat, pred_trans_final, gt_quat, gt_trans, vertices_tensor, is_symmetric=IS_SYMMETRIC)
            scores.append(score)
            
            if score < threshold:
                correct_preds += 1

            # Visualize first few results
            if vis_count < NUM_VISUALIZE:
                # Need to read raw image just for visualization
                rgb_path = os.path.join(test_dataset.rgb_folder, f"{i:06d}.png")
                rgb_img = cv2.imread(rgb_path)
                visualize_pose_result(rgb_img, pred_quat, pred_trans_final, gt_quat, gt_trans, bbox_corners_3d, camera_matrix, i)
                vis_count += 1

    # ================= 4. FINAL RESULTS =================
    total_valid = len(scores)
    mean_score = np.mean(scores) if total_valid > 0 else 0
    accuracy = (correct_preds / total_valid) * 100 if total_valid > 0 else 0

    print("\n" + "=" * 50)
    print(f"📊 INDEPENDENT EVALUATION RESULTS (PURE COORDPOSE)")
    print(f"✅ Metric: {'ADD-S' if IS_SYMMETRIC else 'ADD'}")
    print(f"✅ Mean Error: {mean_score:.6f} m")
    print(f"🎯 Accuracy (< 10% diameter): {accuracy:.2f}%")
    print("=" * 50)

if __name__ == "__main__":
    main()