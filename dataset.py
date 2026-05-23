"""
Module: dataset.py
Description: Data loading and preprocessing for 6D Pose Estimation on RGB-D datasets (LineMOD).
"""

import os
import json
import random
import numpy as np
import cv2
import torch
from scipy.spatial.transform import Rotation as R
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image

# 1. UTILITIES

def load_labels_json(gt_path, num_images):
    """
    Load ground truth JSON, convert 3x3 rotation matrices to quaternions, 
    and return 7D pose tensors [quaternion(4), translation(3)].
    """
    with open(gt_path, 'r') as f:
        gt_data = json.load(f)
        
    labels = []
    for i in range(num_images):
        frame_key = str(i)
        if frame_key not in gt_data or len(gt_data[frame_key]) == 0:
            continue
            
        obj = gt_data[frame_key][0]
        R_matrix = np.array(obj["cam_R_m2c"]).reshape(3, 3)
        quaternion = R.from_matrix(R_matrix).as_quat() # Scipy format: [x, y, z, w]
        translation = np.array(obj["cam_t_m2c"]) / 1000.0 # Convert mm to meters
        
        pose_tensor = torch.tensor(np.concatenate([quaternion, translation]), dtype=torch.float32).unsqueeze(0)
        labels.append(pose_tensor)
        
    return torch.cat(labels, dim=0) if labels else torch.empty((0, 7))

def count_images(folder_path, ext=".png"):
    return len([f for f in os.listdir(folder_path) if f.endswith(ext)])

# 2. SPATIAL TRANSFORM

def apply_spatial_transform(rgb, depth, mask, pose_label, is_train=False, target_size=224):
    """
    Resize images with padding (keep aspect ratio) and apply scale augmentation during training.
    """
    h, w = rgb.shape[:2]
    
    # 1. Calculate base scale to fit the image into the target canvas
    base_scale = target_size / max(h, w)
    
    # 2. Scale augmentation (simulate distance variation)
    zoom_factor = random.uniform(0.35, 1.0) if is_train else 1.0
    final_scale = base_scale * zoom_factor
    
    new_w, new_h = int(w * final_scale), int(h * final_scale)
    
    # 3. Resize images (Use INTER_NEAREST for depth/mask to prevent interpolation artifacts)
    rgb_resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    depth_resized = cv2.resize(depth, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    mask_resized = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    
    # 4. Create blank canvas and paste the resized images at the center
    rgb_canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    depth_canvas = np.zeros((target_size, target_size), dtype=np.float32)
    mask_canvas = np.zeros((target_size, target_size), dtype=np.float32)
    
    y_off = (target_size - new_h) // 2
    x_off = (target_size - new_w) // 2
    
    rgb_canvas[y_off:y_off+new_h, x_off:x_off+new_w] = rgb_resized
    depth_canvas[y_off:y_off+new_h, x_off:x_off+new_w] = depth_resized
    mask_canvas[y_off:y_off+new_h, x_off:x_off+new_w] = mask_resized

    # 5. Adjust Depth and Translation according to the zoom factor
    if is_train:
        depth_canvas = depth_canvas / zoom_factor 
    
    new_pose = pose_label.clone()
    new_pose[4] = new_pose[4] / zoom_factor  # tx
    new_pose[5] = new_pose[5] / zoom_factor  # ty
    new_pose[6] = new_pose[6] / zoom_factor  # tz
    
    return rgb_canvas, depth_canvas, mask_canvas, new_pose

# 3. DATASET CLASS

train_transform = transforms.Compose([
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    transforms.ToTensor() # Converts PIL Image [0, 255] to tensor [0.0, 1.0] and HWC to CHW
])

class DenseFusionDataset(Dataset):
    """ Custom Dataset for reading LineMOD structured RGB-D data. """
    
    def __init__(self, dataset_root, scene_id="000001", transform=None):
        self.rgb_folder = os.path.join(dataset_root, scene_id, "rgb")
        self.depth_folder = os.path.join(dataset_root, scene_id, "depth")
        self.mask_folder = os.path.join(dataset_root, scene_id, "mask")
        self.label_file = os.path.join(dataset_root, scene_id, "scene_gt.json")
        
        self.num_images = count_images(self.rgb_folder)
        print(f"Scene {scene_id}: Found {self.num_images} images.")
        
        self.labels = load_labels_json(self.label_file, self.num_images)
        self.transform = transform
        self.is_train = (transform is not None) 

        self.mask_map = self.build_mask_map()

    def build_mask_map(self):
        """ Map sequential indices to actual mask filenames. """
        mask_files = [f for f in os.listdir(self.mask_folder) if f.endswith('.png')]
        mask_map = {}
        for fname in mask_files:
            idx_str = fname.split('_')[0] 
            idx = int(idx_str)
            mask_map[idx] = fname
        return mask_map

    def __len__(self):
        return self.num_images

    def __getitem__(self, idx):
        try:
            # --- 1. Get file paths ---
            rgb_path = os.path.join(self.rgb_folder, f"{idx:06d}.png")
            depth_path = os.path.join(self.depth_folder, f"{idx:06d}.png")
            mask_fname = self.mask_map.get(idx, None)
            
            if mask_fname is None:
                raise ValueError(f"Mask not found for index {idx}")
            mask_path = os.path.join(self.mask_folder, mask_fname)

            # --- 2. Load raw images ---
            # RGB (uint8)
            rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if rgb is None: raise ValueError(f"Failed to load RGB: {rgb_path}")
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            
            # Depth (float32, meters)
            depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
            
            # Mask (float32, binary 0.0 or 1.0)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = (mask > 128).astype(np.float32)
            
            pose_label = self.labels[idx]

            # 3. Spatial Transforms (Scale & Padding) 
            rgb_canvas, depth_canvas, mask_canvas, updated_pose = apply_spatial_transform(
                rgb, depth, mask, pose_label, is_train=self.is_train, target_size=224
            )

            # 4. Convert to Tensors
            if self.is_train and self.transform:
                # Apply ColorJitter and ToTensor
                rgb_pil = Image.fromarray(rgb_canvas)
                rgb_tensor = self.transform(rgb_pil) 
            else:
                # Direct conversion and normalization for Eval/Test
                rgb_tensor = torch.tensor(rgb_canvas.astype(np.float32) / 255.0).permute(2, 0, 1)

            # Add channel dimension to Depth and Mask -> Shape: [1, 224, 224]
            depth_tensor = torch.tensor(depth_canvas).unsqueeze(0)
            mask_tensor = torch.tensor(mask_canvas).unsqueeze(0)

            return rgb_tensor, depth_tensor, mask_tensor, updated_pose

        except Exception as e:
            print(f"Error loading data at index {idx}: {e}")
            return None
        
def compute_translation_stats(dataloader, device='cuda'):
    """
    Scan the training dataset to compute the Mean and Standard Deviation of translations.
    Useful for dataset normalization prior to training.
    """
    print("⏳ Scanning Training set to compute Translation Mean and Std...")
    all_translations = []
    
    for batch in dataloader:
        if batch is None: continue
        _, _, _, labels = batch
        
        translations = labels[:, 4:] 
        all_translations.append(translations)
        
    all_translations = torch.cat(all_translations, dim=0).to(device)
    
    mean_t = all_translations.mean(dim=0, keepdim=True)
    std_t = all_translations.std(dim=0, keepdim=True)
    
    # Clamp standard deviation to prevent division by zero
    std_t = torch.clamp(std_t, min=1e-6)
    
    return mean_t, std_t