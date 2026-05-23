"""
Module: model.py
Description: Neural Network architectures, custom layers (CoordConv), and custom Loss functions.
"""

import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F

class FeatureExtractor(nn.Module):
    def __init__(self, in_channels, backbone="resnet18", pretrained=True, freeze_backbone=False): 
        super(FeatureExtractor, self).__init__()
        
        self.in_channels = in_channels
        backbone = backbone.lower()
        self.backbone_name = backbone

        if backbone == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            model = models.resnet18(weights=weights)
            
            if in_channels != 3 and in_channels != 1:
                original_conv1 = model.conv1
                model.conv1 = nn.Conv2d(
                    in_channels, 
                    original_conv1.out_channels,
                    kernel_size=original_conv1.kernel_size,
                    stride=original_conv1.stride,
                    padding=original_conv1.padding,
                    bias=False
                )
            
            self.out_dim = model.fc.in_features
            self.feature_extractor = nn.Sequential(*list(model.children())[:-2])
            
        elif backbone == "mobilenetv2":
            weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
            model = models.mobilenet_v2(weights=weights)
            self.out_dim = 1280
            self.feature_extractor = model.features
            
        elif backbone == "mobilenetv3":
            weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
            model = models.mobilenet_v3_large(weights=weights)
            self.out_dim = 960
            self.feature_extractor = model.features
            
        else:
            raise ValueError(f"Backbone '{backbone}' không được hỗ trợ.")

        if freeze_backbone:
            for name, param in self.feature_extractor.named_parameters():
                param.requires_grad = False

        self.pool = nn.AdaptiveAvgPool2d(1) 

    def forward(self, x):
        if self.in_channels == 1:
            x = x.expand(-1, 3, -1, -1) 
            
        x = self.feature_extractor(x)
        x = self.pool(x)
        return x.view(x.size(0), -1)
    

class AddCoords(nn.Module):
    def __init__(self):
        super(AddCoords, self).__init__()

    def forward(self, input_tensor):
        batch_size, _, h, w = input_tensor.size()
        
        # X, Y
        xx_channel = torch.arange(w, dtype=input_tensor.dtype, device=input_tensor.device).repeat(1, h, 1)
        yy_channel = torch.arange(h, dtype=input_tensor.dtype, device=input_tensor.device).repeat(1, w, 1).transpose(1, 2)
        
        # [-1, 1]
        xx_channel = (xx_channel / (w - 1)) * 2 - 1
        yy_channel = (yy_channel / (h - 1)) * 2 - 1
        
        # Adjust shape
        xx_channel = xx_channel.repeat(batch_size, 1, 1, 1)
        yy_channel = yy_channel.repeat(batch_size, 1, 1, 1)
        
        # Combine X, Y into tensor
        out = torch.cat([input_tensor, xx_channel, yy_channel], dim=1)
        return out

class PoseNet(nn.Module):
    def __init__(self):
        super(PoseNet, self).__init__()
        
        self.add_coords = AddCoords()
        
        self.rgb_extractor = FeatureExtractor(in_channels=5, backbone="resnet18", freeze_backbone=False)
        
        self.depth_extractor = FeatureExtractor(in_channels=1, backbone="mobilenetv2", freeze_backbone=True)
        self.mask_extractor = FeatureExtractor(in_channels=1, backbone="mobilenetv3", freeze_backbone=True)

        self.proj_depth = nn.Sequential(
            nn.Linear(self.depth_extractor.out_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU()
        )
        self.proj_mask = nn.Sequential(
            nn.Linear(self.mask_extractor.out_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU()
        )
        
        fused_dim = 1536

        self.shared_fc = nn.Sequential(
            nn.Linear(fused_dim, 1024),
            nn.LayerNorm(1024),
            nn.SiLU(),
            nn.Dropout(0.2), 
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(0.2)
        )

        self.fc_quat = nn.Linear(512, 4)  
        self.fc_trans = nn.Linear(512, 3) 

    def forward(self, rgb, depth, mask):
        rgb_with_coords = self.add_coords(rgb)
        
        f_rgb = self.rgb_extractor(rgb_with_coords)         # [B, 512]
        f_depth = self.proj_depth(self.depth_extractor(depth)) # [B, 512]
        f_mask = self.proj_mask(self.mask_extractor(mask))     # [B, 512]
        
        # Late Fusion
        fused_features = torch.cat((f_rgb, f_depth, f_mask), dim=1) # [B, 1536]
        
        # Go through Shared Network
        shared_out = self.shared_fc(fused_features) # [B, 512]

        # Seperate the predict branch
        quat = self.fc_quat(shared_out)
        trans = self.fc_trans(shared_out)

        # Normalize Quaternion
        quat = F.normalize(quat, p=2, dim=1)

        # Combine ressult
        pose = torch.cat([quat, trans], dim=1)

        return pose, fused_features
    
# CUSTOM LOSS FUNCTION

class PoseLoss(nn.Module):
    """
    Custom loss function for 6D Pose Estimation.
    Combines Cosine Distance for Quaternions and Smooth L1 for Translations.
    """
    def __init__(self, quat_weight=10.0, translation_weight=1.0):
        super(PoseLoss, self).__init__()
        self.quat_weight = quat_weight
        self.translation_weight = translation_weight
        self.trans_loss_fn = nn.SmoothL1Loss() 

    def forward(self, pred_pose, gt_pose):
        """
        pred_pose: Tensor (Batch, 7) - Network output
        gt_pose: Tensor (Batch, 7) - Ground truth (Translation must be NORMALIZED)
        """
        pred_quat = pred_pose[:, :4]
        pred_trans = pred_pose[:, 4:]

        gt_quat = gt_pose[:, :4]
        gt_trans = gt_pose[:, 4:] 

        # 1. QUATERNION LOSS (Handles the q = -q dual equivalence)
        dot_product = torch.abs(torch.sum(pred_quat * gt_quat, dim=1))
        quat_loss = torch.mean(1.0 - dot_product)

        # 2. TRANSLATION LOSS
        trans_loss = self.trans_loss_fn(pred_trans, gt_trans)

        # 3. TOTAL LOSS
        total_loss = (self.quat_weight * quat_loss) + (self.translation_weight * trans_loss)

        return total_loss, quat_loss, trans_loss