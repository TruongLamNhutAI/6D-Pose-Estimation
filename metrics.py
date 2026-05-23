"""
Module: metrics.py
Description: Mathematical operations, coordinate transformations, and evaluation metrics.
"""

import torch
import numpy as np

def normalize_pose_labels(labels, mean_t, std_t, mode="normalize"):
    """
    Normalize or denormalize the translation part of the 6D pose labels.
    Expected input shape: (batch_size, 7) -> [qx, qy, qz, qw, tx, ty, tz]
    """
    if labels.ndim != 2 or labels.shape[1] != 7:
        raise ValueError(f"Expected input shape (batch_size, 7), but got {labels.shape}")

    # Separate Quaternion and Translation
    quaternions = labels[:, :4]
    translations = labels[:, 4:]

    if mode == "normalize":
        # Used during Training
        translations_norm = (translations - mean_t) / std_t
        return torch.cat((quaternions, translations_norm), dim=1)

    elif mode == "denormalize":
        # Used during Inference / Visualization
        translations_denorm = translations * std_t + mean_t
        return torch.cat((quaternions, translations_denorm), dim=1)

    else:
        raise ValueError("Mode must be either 'normalize' or 'denormalize'")

def quat_to_rotmat_tensor(q):
    q = q / q.norm()
    x, y, z, w = q[0], q[1], q[2], q[3]
    R_mat = torch.stack([
        1 - 2*(y**2 + z**2), 2*(x*y - z*w),     2*(x*z + y*w),
        2*(x*y + z*w),       1 - 2*(x**2 + z**2), 2*(y*z - x*w),
        2*(x*z - y*w),       2*(y*z + x*w),       1 - 2*(x**2 + y**2)
    ]).reshape(3, 3)
    return R_mat

def compute_metrics(pred_quat, pred_trans, gt_quat, gt_trans, vertices_tensor, is_symmetric=False):
    R_pred = quat_to_rotmat_tensor(pred_quat)
    R_gt = quat_to_rotmat_tensor(gt_quat)
    
    pred_pts = (R_pred @ vertices_tensor.T + pred_trans.view(3, 1)).T 
    gt_pts = (R_gt @ vertices_tensor.T + gt_trans.view(3, 1)).T        
    
    if is_symmetric:
        dists = torch.cdist(pred_pts.unsqueeze(0), gt_pts.unsqueeze(0)).squeeze(0) 
        return torch.mean(torch.min(dists, dim=1)[0]).item()
    else:
        return torch.mean(torch.norm(pred_pts - gt_pts, dim=1)).item()

def recover_translation_from_camera(mask_224, pred_tz):
    indices = torch.nonzero(mask_224)
    if len(indices) == 0: return 0.0, 0.0 
    
    v_224 = indices[:, 0].float().mean().item()
    u_224 = indices[:, 1].float().mean().item()
    
    u_orig = u_224 / 0.35
    v_orig = (v_224 - 28) / 0.35
    
    fx, fy = 572.4114, 573.2209
    cx, cy = 325.2611, 242.0489
    
    tx = (u_orig - cx) * pred_tz / fx
    ty = (v_orig - cy) * pred_tz / fy
    return tx, ty

def get_3d_bbox_corners(vertices_np):
    min_x, min_y, min_z = np.min(vertices_np, axis=0)
    max_x, max_y, max_z = np.max(vertices_np, axis=0)
    corners = np.array([
        [min_x, min_y, min_z], [max_x, min_y, min_z], [max_x, max_y, min_z], [min_x, max_y, min_z],
        [min_x, min_y, max_z], [max_x, min_y, max_z], [max_x, max_y, max_z], [min_x, max_y, max_z]
    ])
    return corners