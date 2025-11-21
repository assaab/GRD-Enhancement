import torch
from grd_phi import GRDPhiPipeline
from diffusers import MotionAdapter, EulerAncestralDiscreteScheduler
from PIL import Image

def create_gif(frames, path, fps=10):
    frames = [Image.fromarray((frame * 255).astype('uint8')) for frame in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=1000//fps, loop=0)

# 1. Setup Models
device = "cuda" if torch.cuda.is_available() else "cpu"
adapter = MotionAdapter.from_pretrained("guoyww/animatediff-motion-adapter-v1-5-2", torch_dtype=torch.float16)

# 2. Initialize GRD-Phi Pipeline
pipe = GRDPhiPipeline.from_pretrained(
    "emilianJR/epiCRealism",
    motion_adapter=adapter,
    torch_dtype=torch.float16
).to(device)

# 3. Use Euler Ancestral (Best for Stochastic Injection)
pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
pipe.enable_model_cpu_offload()

# 4. Prompt
prompt = "Macro shot of a mechanical owl with golden gears, steam punk, hyperrealistic, volumetric fog, 8k"
neg = "blur, noise, lowres, cartoon"

# 5. Generate with Logic ENABLED
print("Generating with GRD-Phi Logic...")
frames_enhanced = pipe.generate_grd(
    prompt=prompt,
    negative_prompt=neg,
    num_inference_steps=30,
    enable_phi_enhancement=True, # <--- The Magic Switch
    sharpness_gain=2.5,
    noise_injection=0.4,
    seed=999
)
create_gif(frames_enhanced, "output_grd_enhanced.gif")

# 6. Generate WITHOUT Logic (for comparison)
print("Generating Standard Output...")
frames_standard = pipe.generate_grd(
    prompt=prompt,
    negative_prompt=neg,
    num_inference_steps=30,
    enable_phi_enhancement=False,
    seed=999
)
create_gif(frames_standard, "output_standard.gif")
