import torch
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
        sharpness_gain: float = 2.5,   # Boosts high-freq details
        coherence_gain: float = 1.5,   # Penalizes flicker
        noise_injection: float = 0.35, # Injects texture into flat regions
        grd_step_frequency: int = 2,   # Run GRD every N steps
        grd_downsample_factor: int = 2, # Downsample factor for structure tensor
        **kwargs,
    ):
        """
        Runs the diffusion loop with GRD-Phi Manifold intervention.
        """
        device = self._execution_device
        self._init_geometry_engine(device)
        generator = torch.Generator(device).manual_seed(seed)
        
        # 1. Prepare Timesteps
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps

        # 2. Prepare Latents
        latents = torch.randn(
            (1, 4, num_frames, height // 8, width // 8),
            generator=generator,
            device=device,
            dtype=self.dtype
        )
        latents = latents * self.scheduler.init_noise_sigma

        # 3. Encode Prompts
        if isinstance(prompt, str): prompt = [prompt]
        if isinstance(negative_prompt, str): negative_prompt = [negative_prompt]
        elif negative_prompt is None: negative_prompt = [""] * len(prompt)

        pos_embeds, neg_embeds = self.encode_prompt(
            prompt, device, 1, True, negative_prompt
        )
        
        # Handle batching for frames
        pos_embeds = pos_embeds.repeat_interleave(num_frames, dim=0)
        neg_embeds = neg_embeds.repeat_interleave(num_frames, dim=0)
        combined_embeds = torch.cat([neg_embeds, pos_embeds])

        logger.info(f"Starting GRD-Phi Generation. Enhanced={enable_phi_enhancement}")

        # Cache for skipped steps
        cached_sharpness = None
        cached_stability = None
        cached_texture_mask = None

        # 4. Denoising Loop
        for i, t in enumerate(timesteps):
            # Expansion for CFG
            latent_model_input = torch.cat([latents] * 2)
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)

            # Predict Noise
            noise_pred = self.unet(
                latent_model_input,
                t,
                encoder_hidden_states=combined_embeds,
                return_dict=False,
            )[0]
            
            noise_uncond, noise_cond = noise_pred.chunk(2)
            
            # Base Guidance
            guidance_vec = (noise_cond - noise_uncond).float()

            if enable_phi_enhancement:
                # Check if we should run GRD this step
                should_run_grd = (i % grd_step_frequency == 0)
                
                if should_run_grd or cached_sharpness is None:
                    # Calculate Structure Tensor
                    s_energy, t_energy = self.geometry_engine.compute_structure_tensor(noise_cond, downsample_factor=grd_downsample_factor)
                    
                    # Normalize Maps
                    s_map = s_energy / (s_energy.mean() + 1e-6)
                    t_map = t_energy / (t_energy.mean() + 1e-6)
                    
                    # Logarithmic Sharpness (Weber-Fechner Law)
                    # Boosts existing edges naturally
                    cached_sharpness = 1.0 + (torch.log1p(s_map) * sharpness_gain * 0.1)
                    
                    # Temporal Stability
                    # Dampens regions with excessive, non-structural motion
                    cached_stability = torch.exp(-t_map * 0.1 * coherence_gain)
                    
                    # Spectral Injection (Nano Banana Logic)
                    # Injects orthogonal noise into flat regions to induce texture
                    cached_texture_mask = torch.exp(-s_map)
                
                # Use cached values (or newly computed ones)
                sharpness_matrix = cached_sharpness
                stability_matrix = cached_stability
                texture_mask = cached_texture_mask
                
                random_texture = torch.randn_like(guidance_vec) * noise_injection
                
                # Apply Composite
                refined_guidance = (guidance_vec * sharpness_matrix * stability_matrix) + (random_texture * texture_mask * 0.05)
                
                # Dynamic CFG based on Golden Ratio Oscillation
                progress = i / len(timesteps)
                dynamic_cfg = guidance_scale + (1.618 * np.cos(progress * np.pi)) 
                
                final_noise = noise_uncond + (dynamic_cfg * refined_guidance)
            else:
                final_noise = noise_uncond + (guidance_scale * guidance_vec)

            # Ensure final_noise is in the correct dtype (e.g. float16) to avoid errors in next UNet pass
            final_noise = final_noise.to(dtype=self.dtype)

            # Scheduler Step
            latents = self.scheduler.step(final_noise, t, latents).prev_sample

        # 5. Decode Latents (Unified Sliced Decoding to prevent OOM)
        # We manually decode in chunks to save VRAM, regardless of the mode.
        
        # Scale latents back up to VAE expectation
        latents = latents / self.vae.config.scaling_factor
        latents = latents.to(self.dtype)
        
        print(f"DEBUG: latents shape before decode: {latents.shape}")

        b, c, f, h, w_dim = latents.shape
        # Flatten to (B*F, C, H, W)
        latents_flat = latents.permute(0, 2, 1, 3, 4).reshape(b * f, c, h, w_dim)
        print(f"DEBUG: latents_flat shape: {latents_flat.shape}")
        
        decoded_frames = []
        # Decode in chunks of 1 frame to be safe (or larger if memory allows, but 1 is safest)
        chunk_size = 1 
        
        for i in range(0, latents_flat.shape[0], chunk_size):
            batch_latents = latents_flat[i : i + chunk_size]
            with torch.no_grad():
                image = self.vae.decode(batch_latents, return_dict=False)[0]
            decoded_frames.append(image)
            
        image = torch.cat(decoded_frames, dim=0)
        print(f"DEBUG: image shape after cat: {image.shape}")
        
        # Post-processing
        image = (image / 2 + 0.5).clamp(0, 1)
        # (B*F, C, H, W) -> (B*F, H, W, C)
        image = image.cpu().permute(0, 2, 3, 1).float().numpy()
        print(f"DEBUG: final decoded shape: {image.shape}")
        
        decoded = image
        
        return decoded
