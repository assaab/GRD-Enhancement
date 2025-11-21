# GRD-Phi: Riemannian Manifold Injection for Video Diffusion

## 1. Introduction

Standard diffusion models treat video generation as a sequence of latents with scalar guidance. This often leads to "Manifold Collapse"—where textures become smoothed (plastic-like) and motion becomes incoherent (flicker).

**GRD-Phi** is a mathematical intervention that treats the latent space as a Riemannian Manifold. Instead of accepting the model's predicted noise as truth, we analyze its geometric structure in real-time and inject spectral energy to force high-frequency details and temporal consistency.

## 2. The Core Mathematics

### A. The Scharr Structure Tensor

We rely on the Structure Tensor (Second-Moment Matrix) to analyze local geometry. Unlike standard Sobel filters which suffer from angular error, we utilize Scharr Operators, which offer rotational invariance (maximum angular error ~0.13°).

The Structure Tensor $J$ is defined as:

$$J = \nabla u \nabla u^T = \begin{bmatrix} I_x^2 & I_x I_y & I_x I_t \\ I_x I_y & I_y^2 & I_y I_t \\ I_x I_t & I_y I_t & I_t^2 \end{bmatrix}$$

We approximate the Eigenvalues ($\lambda_1, \lambda_2, \lambda_3$) of this tensor to derive two key maps:

*   **Spatial Energy ($E_s$)**: $\text{Trace}(J_{spatial})$. High values indicate edges/texture.
*   **Temporal Energy ($E_t$)**: $\text{Trace}(J_{temporal})$. High values indicate motion flux.

### B. Differential Padding (The Dimension Fix)

A critical innovation in this library is Differential Padding.

*   Spatial gradients require padding only on $(H, W)$.
*   Temporal gradients require padding only on $(F)$.

Mixing these creates dimension mismatches. We decouple the operations to ensure:

$$\text{dim}(\nabla_{spatial} L) \equiv \text{dim}(\nabla_{temporal} L) \equiv \text{dim}(L)$$

### C. Spectral Injection ("Nano Banana" Logic)

To prevent "Gray Blobs" (spectral decay), we do not just filter the noise. We inject stochastic detail into regions where the model is failing to hallucinate texture.

The refined guidance vector $G_{refined}$ is calculated as:

$$G_{refined} = (G_{base} \cdot \alpha_{sharp} \cdot \beta_{stable}) + (\eta \cdot \mathcal{N}(0, I) \cdot e^{-E_s})$$

Where:

*   $\alpha_{sharp}$ (Sharpness): Logarithmic boost based on Spatial Energy (Weber-Fechner Law).
*   $\beta_{stable}$ (Stability): Exponential decay based on Temporal Energy.
*   $\eta$ (Injection): Orthogonal noise injected only where Spatial Energy is low ($e^{-E_s}$), creating texture in flat regions.

## 3. Dynamic Golden Ratio Scheduling

Instead of a static Classifier-Free Guidance (CFG) scale, we oscillate the scale based on the Golden Ratio ($\phi \approx 1.618$).

$$CFG(t) = CFG_{base} + \phi \cdot \cos(\pi \cdot t)$$

This creates a "breathing" effect in the sampling process, allowing the model to explore structure (high variance) and then lock it in (high guidance) rhythmically.
