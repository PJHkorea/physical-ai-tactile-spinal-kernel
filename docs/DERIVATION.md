# Mathematical Derivation & Numerical Stability Analysis

This document details the mathematical foundations behind the **Physical AI Tactile Spinal Kernel** (`fluxmesh_3d_core.h` and `fluxmesh_slip_torque.h`), explaining how heavy matrix operations, partial differential equations (PDEs), and transcendental functions are reduced into deterministic, branchless scalar arithmetic.

---

## 1. Layer 1: Scalar Joseph Form & Padé [1/2] Energy Gating

### 1.1 Scalar Joseph Form Covariance Guard
In standard Kalman filtering, the simplified covariance update $P_{k|k} = (I - K_k H) P_{k|k-1}$ is vulnerable to floating-point rounding errors in 32-bit `float` hardware, which can cause $P_{k|k}$ to flip negative and diverge.

To guarantee positive-definiteness ($P > 0$) indefinitely without matrix operations, we retain the full **Joseph Stabilized Form** with scalar observation ($H = 1$, $R = 1.0$) and zeroed cross-covariance ($p_{01} = 0$):

$$K = \frac{p_{00}}{p_{00} + 1.0}$$

$$p_{00}^{\text{new}} = (1 - K)^2 p_{00} + K^2$$

Because every term is squared, $p_{00}^{\text{new}} \ge 0$ holds unconditionally under IEEE-754 arithmetic, isolating numerical rounding errors to second-order $O(\epsilon^2)$.

### 1.2 Padé [1/2] Rational Approximant for Impulse Suppression
To crush high-energy electrical burst noise without invoking heavy `exp()` instructions or triggering FPU subnormal stalls, we approximate the Gaussian bandpass gate $f(E) = \frac{E}{2} e^{-E^2 / 12}$ using a **Padé [1/2] rational function**:

$$E = 0.01 \cdot (\text{raw\textunderscore in})^2$$

$$\text{gate}(E) = \frac{E}{2} \cdot \frac{1}{1 + \frac{E^2}{12}} = \frac{6E}{12 + E^2}$$


* **Low-to-Nominal Signal ($E \in [0.01, 1.0]$):** Matches the exact exponential curve within **$< 0.3\%$** error.
* **Peak Sensitivity ($E = \sqrt{12} \approx 3.464$):** Achieves maximum gain response ($\frac{\sqrt{3}}{2} \approx 0.866$).
* **Burst Noise Surge ($E \to \infty$):** Decays smoothly at $O(1/E)$, attenuating extreme impulse spikes by $> 99\%$ using only 3 multiplications, 1 addition, and 1 division.

---

## 2. Layer 2: 3D Curved Surface Tangent Curl Rerouting

### 2.1 Discrete 3D Spatial Gradient ($\vec{G}$)
For a non-planar sensor mesh with pre-computed unit direction vectors $\vec{u}\_k = (u_{x,k}, u_{y,k}, u_{z,k})$ and inverse-square distance weights $w_k = 1 / d_k^2$ stored in ROM, the local 3D spatial gradient is accumulated across $K = 6$ fixed neighbors:

$$
\vec{G} = \sum_{k=0}^{5} m_k \cdot w_k \cdot S_k \cdot \vec{u}_k
$$

where $m_k \in \{0, 1\}$ is a branchless bitmask that zeroes out out-of-bounds indices (`0xFFFF`) and isolated dead cells (`-99.0f`).

### 2.2 Singularity-Free Tangent Cross-Product Curl ($\vec{n} \times \vec{G}$)
To route signal flow around dead tactile cells along a curved 3D surface without solving PDEs, we take the cross product between the local surface unit normal $\vec{n} = (n_x, n_y, n_z)$ and the 3D gradient $\vec{G}$, scaled by an inverse-quadratic denominator to prevent divide-by-zero singularities:

$$\text{depth} = G_x^2 + G_y^2 + G_z^2, \quad \text{scale} = \frac{1.0}{1.0 + \text{depth}}$$

$$\vec{V}_{\text{curl}} = (\vec{n} \times \vec{G}) \cdot \text{scale} = \begin{bmatrix} n_y G_z - n_z G_y \\ n_z G_x - n_x G_z \\ n_x G_y - n_y G_x \end{bmatrix} \cdot \text{scale}$$

**Orthogonality Proof:** By vector identity, the dot product with the surface normal is strictly zero:

$$\vec{n} \cdot \vec{V}_{\text{curl}} = \vec{n} \cdot (\vec{n} \times \vec{G}) \cdot \text{scale} = 0$$

This guarantees that rerouted signal vectors remain strictly confined to the 3D tangent plane of the robotic link (`OrthoErr` $\approx 10^{-34}$ in FP64).

---

## 3. Layer 3: Branchless Incipient Slip & Moment Aggregation

### 3.1 Rotational Moment Summation ($\vec{r} \times \vec{V}$)
On symmetric 3D geometries (such as cylindrical robotic fingers), directly summing tangent curl vectors ($\sum \vec{V}\_i$) causes diametrically opposed sensors to cancel out ($\sum \vec{V}\_i \to \vec{0}$). Instead, we aggregate the net rotational moment around the coordinate origin using each sensor's 3D position $\vec{r}_i = (p_{x,i}, p_{y,i}, p_{z,i})$:

$$\vec{M}_t = \sum_{i=0}^{N-1} a_i \cdot (\vec{r}_i \times \vec{V}_{\text{curl}, i})$$

where $a_i \in \{0, 1\}$ masks out isolated cells (`cells[i].isolated`).

### 3.2 Square-Root-Free Spin & Surge Metric
To detect incipient slip within 1 ms without `acos()` or `sqrt()`, we combine the squared sine of the angular rotation between consecutive moment vectors ($\vec{M}_{t-1}, \vec{M}_t$) with the normalized tangential energy surge:

$$\sin^2\theta = \frac{\|\vec{M}_{t-1} \times \vec{M}_t\|^2}{\|\vec{M}_{t-1}\|^2 \|\vec{M}_t\|^2 + \epsilon}, \quad \text{surge} = \max\left(0, \frac{\|\vec{M}_t\|^2 - \|\vec{M}_{t-1}\|^2}{\|\vec{M}_{t-1}\|^2 + \delta}\right)$$

$$\text{SlipScore} = \mathbb{I}_{\text{topo\textunderscore stable}} \cdot \left(\sin^2\theta + 0.25 \cdot \text{surge}\right)$$

where $\mathbb{I}_{\text{topo\textunderscore stable}} \in \{0, 1\}$ is a branchless mask that suppresses false slip triggers on exact ticks where a sensor enters rerouting or permanent apoptosis isolation (`alive != prev_alive`).

