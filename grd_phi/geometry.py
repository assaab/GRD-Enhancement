import torch
import torch.nn.functional as F
from typing import Tuple

class ManifoldGeometry:
    """
    Handles the Riemannian Geometry calculations for the GRD-Phi pipeline.
    Includes Scharr Operators and Differential Padding logic.
    """
    def __init__(self, device: torch.device, dtype: torch.dtype):
        self.device = device
        self.dtype = dtype # Internal computation often requires FP32, but we store inputs as needed
        
        # === 1. SCHARR KERNELS (Rotational Invariance) ===
        # Standard Sobel is too blocky. Scharr minimizes angular error.
        # We divide by 32.0 to normalize the gradient magnitude.
        
        # Spatial X (Detects Vertical Edges)
        scharr_x = torch.tensor([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=torch.float32) / 32.0
        # Spatial Y (Detects Horizontal Edges)
        scharr_y = torch.tensor([[-3, -10, -3], [0, 0, 0], [3, 10, 3]], dtype=torch.float32) / 32.0
        
        self.k_x = scharr_x.view(1, 1, 1, 3, 3).to(device=self.device)
        self.k_y = scharr_y.view(1, 1, 1, 3, 3).to(device=self.device)
        
        # Temporal T (Central Difference)
        # [-0.5, 0, 0.5] captures flow direction smoothly.
        self.k_t = torch.zeros((1, 1, 3, 1, 1), device=self.device, dtype=torch.float32)
        self.k_t[0,0,0,0,0] = -0.5
        self.k_t[0,0,2,0,0] = 0.5

    # Attempt to compile the function for speedup
    try:
        import torch._dynamo
        _compile = torch.compile
    except:
        def _compile(func): return func

    @_compile
    def compute_structure_tensor(self, latents: torch.Tensor, downsample_factor: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes the Eigen-Energy of the Structure Tensor.
        
        CRITICAL MATH: Uses Differential Padding to ensure Spatial and Temporal
        convolutions return tensors of identical dimensions to the input.
        
        Returns:
            s_energy: Spatial Edge Energy (Texture Map)
            t_energy: Temporal Flow Energy (Motion Map)
        """
        # We strictly compute gradients in float32 to avoid underflow
        x = latents.float()
        
        # === DOWNSAMPLING ===
        if downsample_factor > 1:
            # x is (B, C, F, H, W)
            # We only downsample spatial dimensions H, W
            b, c, f, h, w = x.shape
            # Reshape to (B*C*F, 1, H, W) for 2D interpolation or use 3D if supported well
            # 3D interpolate is (B, C, D, H, W). We can use that.
            x = F.interpolate(x, scale_factor=(1.0, 1.0/downsample_factor, 1.0/downsample_factor), mode='trilinear', align_corners=False)
            
        b, c, f, h, w = x.shape
        x_vol = x.reshape(b*c, 1, f, h, w)
        
        # === DIFFERENTIAL PADDING ===
        # 1. Spatial Padding (Pad H, W only)
        # Format: (left, right, top, bottom, front, back)
        x_pad_s = F.pad(x_vol, (1,1,1,1,0,0), mode='replicate')
        
        # 2. Temporal Padding (Pad F only)
        x_pad_t = F.pad(x_vol, (0,0,0,0,1,1), mode='replicate')
        
        # === CONVOLUTION ===
        Ix = F.conv3d(x_pad_s, self.k_x)
        Iy = F.conv3d(x_pad_s, self.k_y)
        It = F.conv3d(x_pad_t, self.k_t)
        
        # === EIGEN APPROXIMATION ===
        # Trace of the Spatial Structure Tensor (Ix^2 + Iy^2)
        s_energy = Ix**2 + Iy**2
        
        # Trace of the Temporal component
        t_energy = It**2
        
        # Reshape back to (B, C, F, H, W) and average across channels
        # This gives us a single heatmap for the whole latent block
        s_energy = s_energy.reshape(b, c, f, h, w).mean(dim=1, keepdim=True)
        t_energy = t_energy.reshape(b, c, f, h, w).mean(dim=1, keepdim=True)
        
        # === UPSAMPLING ===
        if downsample_factor > 1:
             s_energy = F.interpolate(s_energy, size=(latents.shape[2], latents.shape[3], latents.shape[4]), mode='trilinear', align_corners=False)
             t_energy = F.interpolate(t_energy, size=(latents.shape[2], latents.shape[3], latents.shape[4]), mode='trilinear', align_corners=False)

        return s_energy, t_energy
