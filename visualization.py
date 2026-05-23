"""
Module: visualization.py
Description: Functions for data visualization and projecting 3D bounding boxes onto 2D images.
"""

import cv2
import random
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R

def visualize_dataset(dataset, num_samples=3):
    """
    Visualize RGB inputs, masks, and depth maps from the DenseFusion dataset.
    """
    if len(dataset) == 0:
        print("❌ Dataset is empty!")
        return

    valid_indices = []
    for i in range(len(dataset)):
        if dataset[i] is not None:
            valid_indices.append(i)
        if len(valid_indices) >= num_samples * 2:
            break
            
    indices = random.sample(valid_indices, min(num_samples, len(valid_indices)))
    
    for i, idx in enumerate(indices):
        rgb_tensor, depth_tensor, mask_tensor, pose_label = dataset[idx]

        # Denormalize Tensor to Numpy Array for Matplotlib
        rgb_img = rgb_tensor.permute(1, 2, 0).numpy()
        
        # if rgb_tensor already Normalize by ImageNet (minus value), need to be clipped
        rgb_img = np.clip(rgb_img, 0, 1) 
        
        depth_img = depth_tensor.squeeze(0).numpy()
        mask_img = mask_tensor.squeeze(0).numpy()

        fig, axs = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle(f"Sample {idx} | Tz: {pose_label[6].item():.4f}m", fontsize=14, fontweight='bold')
        
        axs[0].imshow(rgb_img)
        axs[0].set_title("1. Input RGB (Augmented)")
        axs[0].axis('off')

        axs[1].imshow(mask_img, cmap='gray')
        axs[1].set_title("2. Input Mask")
        axs[1].axis('off')
        
        # Normalize depth to [0, 255] for heatmap visualization
        depth_norm = cv2.normalize(depth_img, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        axs[2].imshow(depth_norm, cmap='jet') 
        axs[2].set_title("3. Input Depth Heatmap")
        axs[2].axis('off')

        plt.tight_layout()
        plt.show()

def visualize_pose_result(rgb_img, pred_quat, pred_trans, gt_quat, gt_trans, bbox_corners_3d, camera_matrix, idx):
    """
    Project 3D bounding boxes (Ground Truth vs. Prediction) onto the 2D image plane.
    Green: Ground Truth | Red/Blue: Prediction.
    """
    display_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
    gt_trans_np = gt_trans.cpu().numpy()
    pred_trans_np = pred_trans.cpu().numpy()
    
    R_gt = R.from_quat(gt_quat.cpu().numpy()).as_matrix()
    R_pred = R.from_quat(pred_quat.cpu().numpy()).as_matrix()

    # Project Ground Truth (Green)
    pts_3d_gt = (R_gt @ bbox_corners_3d.T).T + gt_trans_np
    pts_2d_gt, _ = cv2.projectPoints(pts_3d_gt, np.zeros(3), np.zeros(3), camera_matrix, None)
    
    # Project Prediction (Red/Blue)
    pts_3d_pred = (R_pred @ bbox_corners_3d.T).T + pred_trans_np
    pts_2d_pred, _ = cv2.projectPoints(pts_3d_pred, np.zeros(3), np.zeros(3), camera_matrix, None)

    # Define 12 edges of the 3D bounding box
    lines = [(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5), (2,6), (3,7)]
    pts_2d_gt = pts_2d_gt.squeeze().astype(int)
    pts_2d_pred = pts_2d_pred.squeeze().astype(int)
    
    for start, end in lines:
        cv2.line(display_img, tuple(pts_2d_gt[start]), tuple(pts_2d_gt[end]), (0, 255, 0), 2)
        cv2.line(display_img, tuple(pts_2d_pred[start]), tuple(pts_2d_pred[end]), (255, 0, 0), 2)

    # Calculate translation errors (cm)
    err_x = abs(gt_trans_np[0] - pred_trans_np[0]) * 100
    err_y = abs(gt_trans_np[1] - pred_trans_np[1]) * 100
    err_z = abs(gt_trans_np[2] - pred_trans_np[2]) * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={'width_ratios': [1.5, 1]})
    
    ax1.imshow(display_img)
    ax1.set_title(f"Sample {idx} | Green: GT | Red: Pred")
    ax1.axis('off')
    
    bars = ax2.bar(['ΔX', 'ΔY', 'ΔZ'], [err_x, err_y, err_z], color=['blue', 'orange', 'red'])
    ax2.set_title("Translation Error (cm)")
    ax2.set_ylabel("cm")
    
    for bar in bars:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 0.1, f'{yval:.2f}', ha='center', va='bottom')
        
    plt.tight_layout()
    plt.show()