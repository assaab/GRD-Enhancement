import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional, Union, List, Callable, Dict, Any
from diffusers import AnimateDiffPipeline, MotionAdapter
from diffusers.schedulers import EulerAncestralDiscreteScheduler
from diffusers.utils import logging
from .geometry import ManifoldGeometry

logger = logging.get_logger(__name__)

class GRDPhiPipeline(AnimateDiffPipeline):
    """
    GRD-Phi Pipeline: AnimateDiff extended with Golden Ratio Manifold Injection.
    
    This pipeline implements 'Spectral Injection' logic to enhance texture (Spatial Energy)
    and consistency (Temporal Energy) during the diffusion process.
    """
    
    def __init__(
        self,
        vae,
        text_encoder,
        tokenizer,
        unet,
        motion_adapter,
        scheduler,
        feature_extractor=None,
        image_encoder=None,
    ):
        super().__init__(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            motion_adapter=motion_adapter,
            scheduler=scheduler,
            feature_extractor=feature_extractor,
            image_encoder=image_encoder,
        )
        self.geometry_engine = None

    def _init_geometry_engine(self, device):
        """Lazy initialization of the geometry engine to handle device placement."""
        if self.geometry_engine is None or self.geometry_engine.device != device:
            self.geometry_engine = ManifoldGeometry(device, self.dtype)

    def compute_geometric_mask(self, latents: torch.Tensor) -> torch.Tensor:
        """
        Computes the Geometric Coherence Mask using the Structure Tensor (Eigen-Analysis).
        Adapted for Pyramidal ITO logic.
        """
        # We can reuse our ManifoldGeometry engine for the heavy lifting if possible,
        # but the user's snippet has specific 2D pooling logic. 
        # Let's stick to the user's logic for exact reproduction of the "Pyramidal" effect,
        # but use our ManifoldGeometry class to keep it clean if it matches.
        # The user's code uses 2D Sobel and 2D pooling. Our ManifoldGeometry is 3D.
        # To be safe and strictly follow the requested logic, I will implement the specific 2D logic here
        # or add it to ManifoldGeometry. Adding to ManifoldGeometry is cleaner.
        
        # However, for this step, I will implement it inside the pipeline to ensure 
        # we don't break the existing 3D logic in geometry.py without careful testing.
        
        x = latents.float()
        b, c, f, h, w = x.shape
        # Treat frames as batch for 2D spatial analysis
        x_flat = x.permute(0, 2, 1, 3, 4).reshape(b*f*c, 1, h, w)
        
        # Sobel Kernels (On the fly or cached)
        if not hasattr(self, 'sobel_x'):
            self.sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=self.device, dtype=torch.float32).view(1,1,3,3)
            self.sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=self.device, dtype=torch.float32).view(1,1,3,3)
            
        pad = (1, 1, 1, 1)
        x_pad = F.pad(x_flat, pad, mode='replicate')
        Ix = F.conv2d(x_pad, self.sobel_x)
        Iy = F.conv2d(x_pad, self.sobel_y)
        
        Ix2 = F.avg_pool2d(Ix ** 2, kernel_size=3, stride=1, padding=1)
        Iy2 = F.avg_pool2d(Iy ** 2, kernel_size=3, stride=1, padding=1)
        IxIy = F.avg_pool2d(Ix * Iy, kernel_size=3, stride=1, padding=1)
        
        trace = Ix2 + Iy2
        det = (Ix2 * Iy2) - (IxIy ** 2)
        
        # Eigenvalues
        delta = torch.sqrt(torch.clamp(trace**2 - 4*det, min=1e-6))
        lambda1 = (trace + delta) / 2
        lambda2 = (trace - delta) / 2
        
        denom = lambda1 + lambda2 + 1e-6
        coherence = ((lambda1 - lambda2) / denom) ** 2
        
        # Reshape back
        coherence = coherence.reshape(b, f, c, h, w).permute(0, 2, 1, 3, 4)
        
        # Average across channels for a single mask
        coherence = coherence.mean(dim=1, keepdim=True)
        
        return coherence.to(self.dtype)

    @torch.no_grad()
    def generate_grd(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        num_inference_steps: int = 35,
        guidance_scale: float = 7.5,
        width: int = 512,
        height: int = 512,
        num_frames: int = 16,
        seed: int = 42,
        # === GRD-PHI PARAMETERS ===
        enable_phi_enhancement: bool = True,
        enable_pyramidal: bool = False, # <--- NEW: Pyramidal Mode
        pyramidal_scale_factor: float = 1.5,
        sharpness_gain: float = 2.5,
        coherence_gain: float = 1.5,
        noise_injection: float = 0.35,
        grd_step_frequency: int = 2,
        grd_downsample_factor: int = 2,
        **kwargs,
    ):
        """
        Runs the diffusion loop. Supports both Standard GRD and Pyramidal Geometric ITO.
        """
        device = self._execution_device
        self._init_geometry_engine(device)
        generator = torch.Generator(device).manual_seed(seed)
        
        # 1. Encode Prompts
        if isinstance(prompt, str): prompt = [prompt]
        if isinstance(negative_prompt, str): negative_prompt = [negative_prompt]
        elif negative_prompt is None: negative_prompt = [""] * len(prompt)

        pos_embeds, neg_embeds = self.encode_prompt(
            prompt, device, 1, True, negative_prompt
        )
        pos_embeds = pos_embeds.repeat_interleave(num_frames, dim=0)
        neg_embeds = neg_embeds.repeat_interleave(num_frames, dim=0)
        combined_embeds = torch.cat([neg_embeds, pos_embeds])

        logger.info(f"Starting Generation. Pyramidal={enable_pyramidal}, Enhanced={enable_phi_enhancement}")

        # === PYRAMIDAL LOGIC ===
        if enable_pyramidal:
            # Phase 1: Base Resolution
            base_w = int(width / pyramidal_scale_factor)
            base_h = int(height / pyramidal_scale_factor)
            base_w = (base_w // 8) * 8
            base_h = (base_h // 8) * 8
            
            print(f"Pyramidal Phase 1: {base_w}x{base_h} -> Phase 2: {width}x{height}")
            
            self.scheduler.set_timesteps(num_inference_steps, device=device)
            timesteps = self.scheduler.timesteps
            
            latents = torch.randn(
                (1, 4, num_frames, base_h // 8, base_w // 8),
                generator=generator, device=device, dtype=self.dtype
            )
            latents = latents * self.scheduler.init_noise_sigma
            
            # Kappas for Phase 1 (Uniform)
            kappas_1 = (10.0 * (torch.ones(len(timesteps))/len(timesteps))).to(device).tolist()
            
            # --- LOOP PHASE 1 ---
            for i, t in enumerate(timesteps):
                latent_input = torch.cat([latents] * 2)
                latent_input = self.scheduler.scale_model_input(latent_input, t)
                
                noise_pred = self.unet(latent_input, t, encoder_hidden_states=combined_embeds, return_dict=False)[0]
                noise_uncond, noise_cond = noise_pred.chunk(2)
                
                # ITO Logic
                diff = (noise_cond - noise_uncond).float()
                q = diff.pow(2).mean().item()
                lambda_k = float(np.sqrt(max(0.0, (2.0 * kappas_1[i]) / (q + 1e-9))))
                lambda_k = max(3.0, min(lambda_k, 8.0))
                
                final_noise = noise_uncond + lambda_k * diff
                latents = self.scheduler.step(final_noise, t, latents).prev_sample
                
            # Phase 2: Upscale & Refine
            # Interpolate
            b, c, f, h_small, w_small = latents.shape
            latents_reshaped = latents.permute(0, 2, 1, 3, 4).reshape(b*f, c, h_small, w_small)
            latents_upscaled = F.interpolate(latents_reshaped.float(), size=(height//8, width//8), mode='bicubic', align_corners=False).to(self.dtype)
            latents = latents_upscaled.reshape(b, f, c, height//8, width//8).permute(0, 2, 1, 3, 4)
            
            # Add Noise (Refine last 60%)
            refine_steps = int(num_inference_steps * 0.6)
            self.scheduler.set_timesteps(num_inference_steps, device=device)
            start_timestep = self.scheduler.timesteps[-refine_steps]
            noise = torch.randn_like(latents, dtype=self.dtype)
            latents = self.scheduler.add_noise(latents, noise, start_timestep.unsqueeze(0))
            timesteps_refine = self.scheduler.timesteps[-refine_steps:]
            
            # Geometric ITO Budget
            x_sched = torch.linspace(-2, 2, len(timesteps_refine))
            w_refine = torch.exp(-0.5 * x_sched**2)
            w_refine = w_refine / w_refine.sum()
            kappas_2 = (15.0 * w_refine).to(device).tolist()
            
            # --- LOOP PHASE 2 ---
            for i, t in enumerate(timesteps_refine):
                latent_input = torch.cat([latents] * 2)
                latent_input = self.scheduler.scale_model_input(latent_input, t)
                
                noise_pred = self.unet(latent_input, t, encoder_hidden_states=combined_embeds, return_dict=False)[0]
                noise_uncond, noise_cond = noise_pred.chunk(2)
                
                guidance_vector = (noise_cond - noise_uncond).float()
                
                # Geometric Mask
                coherence = self.compute_geometric_mask(noise_cond)
                edge_boost = 2.5
                smooth_factor = 0.5
                guidance_mask = (coherence * edge_boost) + ((1 - coherence) * smooth_factor)
                
                # Budgeting
                q_geom = (guidance_vector * guidance_mask).pow(2).mean().item()
                lambda_k = float(np.sqrt(max(0.0, (2.0 * kappas_2[i]) / (q_geom + 1e-9))))
                lambda_k = max(3.0, min(lambda_k, 9.0))
                
                final_noise = noise_uncond + lambda_k * (guidance_vector * guidance_mask)
                latents = self.scheduler.step(final_noise, t, latents).prev_sample

        else:
            # === STANDARD GRD LOGIC ===
            self.scheduler.set_timesteps(num_inference_steps, device=device)
            timesteps = self.scheduler.timesteps
            
            latents = torch.randn(
                (1, 4, num_frames, height // 8, width // 8),
                generator=generator, device=device, dtype=self.dtype
            )
            latents = latents * self.scheduler.init_noise_sigma
            
            cached_sharpness = None
            cached_stability = None
            cached_texture_mask = None
            
            for i, t in enumerate(timesteps):
                latent_model_input = torch.cat([latents] * 2)
                latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
                
                noise_pred = self.unet(latent_model_input, t, encoder_hidden_states=combined_embeds, return_dict=False)[0]
                noise_uncond, noise_cond = noise_pred.chunk(2)
                guidance_vec = (noise_cond - noise_uncond).float()
                
                if enable_phi_enhancement:
                    should_run_grd = (i % grd_step_frequency == 0)
                    if should_run_grd or cached_sharpness is None:
                        s_energy, t_energy = self.geometry_engine.compute_structure_tensor(noise_cond, downsample_factor=grd_downsample_factor)
                        s_map = s_energy / (s_energy.mean() + 1e-6)
                        t_map = t_energy / (t_energy.mean() + 1e-6)
                        cached_sharpness = 1.0 + (torch.log1p(s_map) * sharpness_gain * 0.1)
                        cached_stability = torch.exp(-t_map * 0.1 * coherence_gain)
                        cached_texture_mask = torch.exp(-s_map)
                    
                    random_texture = torch.randn_like(guidance_vec) * noise_injection
                    refined_guidance = (guidance_vec * cached_sharpness * cached_stability) + (random_texture * cached_texture_mask * 0.05)
                    
                    # Dynamic CFG
                    progress = i / len(timesteps)
                    dynamic_cfg = guidance_scale + (1.618 * np.cos(progress * np.pi))
                    final_noise = noise_uncond + (dynamic_cfg * refined_guidance)
                else:
                    final_noise = noise_uncond + (guidance_scale * guidance_vec)
                
                final_noise = final_noise.to(dtype=self.dtype)
                latents = self.scheduler.step(final_noise, t, latents).prev_sample

        # 5. Decode Latents
        latents = latents / self.vae.config.scaling_factor
        latents = latents.to(self.dtype)
        b, c, f, h, w_dim = latents.shape
        latents_flat = latents.permute(0, 2, 1, 3, 4).reshape(b * f, c, h, w_dim)
        
        decoded_frames = []
        chunk_size = 1 
        for i in range(0, latents_flat.shape[0], chunk_size):
            batch_latents = latents_flat[i : i + chunk_size]
            with torch.no_grad():
                image = self.vae.decode(batch_latents, return_dict=False)[0]
            decoded_frames.append(image)
            
        image = torch.cat(decoded_frames, dim=0)
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).float().numpy()
        
        return image
