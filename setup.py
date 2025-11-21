from setuptools import setup, find_packages

setup(
    name="grd_phi",
    version="1.0.0",
    description="Riemannian Manifold Injection for AnimateDiff - The Golden Ratio Logic",
    author="GRD Research",
    packages=find_packages(),
    install_requires=[
        "torch",
        "numpy",
        "diffusers>=0.24.0",
        "transformers",
        "accelerate",
        "safetensors"
    ],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
