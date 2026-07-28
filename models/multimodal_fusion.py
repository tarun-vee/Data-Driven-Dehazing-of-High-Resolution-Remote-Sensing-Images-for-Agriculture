import torch
import torch.nn as nn

class FeatureExpansion(nn.Module):
    def __init__(self, input_dim=128, spatial_dim=8):
        super(FeatureExpansion, self).__init__()
        self.spatial_dim = spatial_dim
        self.output_dim = 128
        
        # 128 -> Dense(256) -> ReLU -> Dense(512) -> ReLU -> Dense(8x8x128)
        self.expansion = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.spatial_dim * self.spatial_dim * self.output_dim)
        )
        
    def forward(self, x):
        # x is (B, 128)
        x = self.expansion(x)
        # Spatial Broadcast / Reshape: (B, 128, 8, 8)
        x = x.view(-1, self.output_dim, self.spatial_dim, self.spatial_dim)
        return x

class MultimodalFusion(nn.Module):
    def __init__(self):
        super(MultimodalFusion, self).__init__()
        self.feature_expansion = FeatureExpansion()
        
    def forward(self, f_cnn, p_metadata):
        # f_cnn: (B, 1024, 8, 8)
        # p_metadata: (B, 128)
        
        # 1. Feature Expansion & Spatial Broadcast
        p_prime = self.feature_expansion(p_metadata) # (B, 128, 8, 8)
        
        # 2. Channel-wise Concatenation
        # Concatenate along channel dimension (dim=1)
        f_fused = torch.cat([f_cnn, p_prime], dim=1) # (B, 1152, 8, 8)
        
        return f_fused, p_prime
