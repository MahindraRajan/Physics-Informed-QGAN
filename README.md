# Physics-Guided Quantum Generative Learning for Rapid Inverse Design of High-Q Metasurface-Based Sensors

A hybrid **physics-informed neural network (PINN) + quantum GAN (QGAN)** framework for **fast, scalable inverse design of high-Q dielectric metasurface sensors**.  
By embedding an analytical **Fano-resonance model** directly into the adversarial loss landscape (with Bayesian-optimized weights `λ_A = 26`, `λ_ν₀ = 14`, `λ_Q = 26`), the framework enforces spectral fidelity and enables out-of-distribution (OOD) discovery of high-FOM sensing geometries.

Key results from the paper (*IEEE Sensors Journal*, 2026 — Sreeraj Rajan Warrier & Jayasri Dontabhaktuni):

- **200× fewer training samples** (100 samples for QGAN + PINN)
- **24× faster convergence** compared to classical counterparts
- **OOD quality factors exceeding 10⁵** (~2 orders of magnitude above the training baseline)
- **Spectrum MSE of `(1.0 ± 0.5) × 10⁻⁵`** in the 100-sample low-data regime
- **Validated on real quantum hardware** (IBM Quantum `ibm_torino` processor)

---

## Training Data

The absorption spectra used in this project are **taken from the dataset provided by the [UCLA Raman Lab – Multiclass Metasurface Inverse Design project](https://github.com/Raman-Lab-UCLA/Multiclass_Metasurface_InverseDesign)**.  

- The paper covers the mid-infrared wavelength range **4–16 μm** (**18.74–74.95 THz**), using 3,000 unit-cell patterns for GAN + PINN and a compact **100-sample** dataset for QGAN + PINN (and the Table II low-data ablation).
- Each row in `absorptionData_HybridGAN.csv` corresponds to a unique **structure ID** (`Var1_1`) followed by spectral values (`Var1_2 … Var1_801`).
- The spectra are converted into **frequency domain (THz)** for Fano lineshape fitting using [**`fitting.py`**](https://github.com/MahindraRajan/Physics-Informed-QGAN/blob/main/code/fitting.py). *(Note: `fitting.py` currently defaults to `WAVELENGTH_MIN_UM = 4.0` and `WAVELENGTH_MAX_UM = 12.0`.)*

```
C. Yeung, et al. Global Inverse Design across Multiple Photonic Structure Classes Using Generative Deep Learning. Advanced Optical Materials, 2021.
```

---

## Pipeline Overview

| Stage | Key files & roles | Notes |
| :--- | :--- | :--- |
| **1. Spectral pre-processing** | `fitting.py` | Reads raw absorption spectra (`absorptionData_HybridGAN.csv`), converts wavelengths to frequency (THz), fits a Fano lineshape to extract `A0`, `w0_THz`, `Gamma_THz`, and `q`, normalizes them, and saves `fano_fit_results.csv`. |
| **2. Latent-space autoencoder** | `models.py` (`IWAE` class), `train_iwae_abs.py` | Pre-trains the Importance-Weighted Autoencoder (IWAE) to compress 64×64 RGB metasurface images into a 9-D latent space (`pretrained_iwae.pth`), kept frozen during QGAN training. |
| **3. Adversarial training with physics constraints** | Classical path: `train-test-gan-pinn.py`<br>Quantum path: `train-test-qgan-pinn.py` | Combines adversarial generation with a dual-headed discriminator (real/fake classification + sigmoid-activated physics regression head) and the Fano physics-informed loss (`λ_A = 26`, `λ_ν₀ = 14`, `λ_Q = 26`). In the quantum path, the generator is a 9-qubit PennyLane VQC (`QuantumGenerator`). |
| **4. Design validation / inverse design** | `validation-gan-pinn.py`, `validation-qgan-pinn.py` | Optimizes normalized Fano parameters toward target `A_target`, `w0_target`, and `Q_min`, generates the corresponding metasurface geometry, and applies Gaussian filtering / binarization for downstream FEM simulation. |
| **5. IBM Quantum hardware validation** | `hardware_validation.py` | Runs the trained `QuantumGenerator` on IBM Quantum's `ibm_torino` Heron processor via PennyLane–Qiskit (`shots=4096`, `optimization_level=3`, `resilience_level=2` with ZNE/TREX error mitigation) and decodes the measured Pauli-Z expectation values through the frozen IWAE decoder. |

---

## Project Structure & Python File Descriptions

All Python scripts are located inside the [**`code/`**](https://github.com/MahindraRajan/Physics-Informed-QGAN/tree/main/code) folder:

- [**`fitting.py`**](https://github.com/MahindraRajan/Physics-Informed-QGAN/blob/main/code/fitting.py)  
  Fits **Fano resonance parameters** to all absorption spectra in the dataset and normalizes the outputs.  
  - Input: CSV (`absorptionData_HybridGAN.csv`) with structure IDs and spectra  
  - Converts wavelength (µm) to frequency (THz) using `ν = c / λ`  
  - Fits the **Fano lineshape**:  
    $$A(\nu) = A_0 \cdot \frac{(q + \delta)^2}{1 + \delta^2}, \quad \delta = \frac{2(\nu - \nu_0)}{\Gamma}$$  
  - Extracted parameters per structure: `A0` (amplitude), `w0_THz` (resonance frequency, THz), `Gamma_THz` (linewidth, THz), `q` (asymmetry factor)  
  - CSV output column order:  
    ```
    structure_name, A0, w0_THz, Gamma_THz, q
    ```

- [**`models.py`**](https://github.com/MahindraRajan/Physics-Informed-QGAN/blob/main/code/models.py)  
  Contains shared model definitions:  
  - `IWAE`: encoder/decoder with importance-weighted training (compresses 64×64 RGB images to 9-D latent vectors)  
  - `BetaVAE`: baseline variational autoencoder  
  - `Discriminator`: dual-headed latent-space MLP with real/fake head and sigmoid-activated 4-D physics regression head  
  - `QuantumGenerator`: parameterized 9-qubit Variational Quantum Circuit (VQC) with `RY` rotations, cyclic `CNOT` entanglement, and Pauli-Z expectation measurements  

- [**`train_iwae_abs.py`**](https://github.com/MahindraRajan/Physics-Informed-QGAN/blob/main/code/train_iwae_abs.py)  
  Pre-trains the **Importance-Weighted Autoencoder (IWAE)** on 64×64 RGB metasurface image datasets.  
  - Logs loss per epoch  
  - Saves pretrained model `pretrained_iwae.pth`  
  - Plots training curves (`losses-iwae-abs.png`)  

- [**`train-test-qgan-pinn.py`**](https://github.com/MahindraRajan/Physics-Informed-QGAN/blob/main/code/train-test-qgan-pinn.py)  
  Implements the **QGAN + PINN** hybrid training pipeline (`lrG = 1e-5`, `lrD = 1e-4`, `batch_size = 16`).  
  - Uses sequential `MetasurfaceDataset` pairing images with normalized Fano parameters  
  - Connects the PennyLane `QuantumGenerator`, dual-headed `Discriminator`, and frozen pretrained `IWAE` decoder  
  - Applies bounded `physics_constraint_loss` with Bayesian-optimized weights (`λ_A = 26`, `λ_ν₀ = 14`, `λ_Q = 26`)  
  - Saves `final_generator_qgan_iwae.pth`, `final_discriminator_qgan_iwae.pth`, loss curves, and conditional generated grids  

- [**`train-test-gan-pinn.py`**](https://github.com/MahindraRajan/Physics-Informed-QGAN/blob/main/code/train-test-gan-pinn.py)  
  Baseline **classical GAN + PINN** framework.  
  - Convolutional generator and dual-headed CNN discriminator operating directly in 64×64 image space  
  - Trains with bounded `physics_constraint_loss` and MSE physics supervision on real samples  
  - Saves `netG.pth`, `netD.pth`, and plots loss curves and conditional samples  

- [**`validation-qgan-pinn.py`**](https://github.com/MahindraRajan/Physics-Informed-QGAN/blob/main/code/validation-qgan-pinn.py)  
  Validates trained **QGAN + PINN** models.  
  - Optimizes normalized Fano parameters for target absorption, resonance frequency, and `Q_min`  
  - Generates metasurface designs via the frozen `IWAE` decoder and applies Gaussian filtering/binarization  

- [**`validation-gan-pinn.py`**](https://github.com/MahindraRajan/Physics-Informed-QGAN/blob/main/code/validation-gan-pinn.py)  
  Validates the classical **GAN + PINN** model.  
  - Optimizes design parameters for target spectral constraints  
  - Generates RGB and binary metasurface outputs for COMSOL evaluation  

- [**`hardware_validation.py`**](https://github.com/MahindraRajan/Physics-Informed-QGAN/blob/main/code/hardware_validation.py)  
  Executes the trained **QGAN + PINN** quantum generator on **IBM Quantum** hardware (`ibm_torino` superconducting processor).  
  - Connects via `qiskit_ibm_runtime` and PennyLane's `qiskit.remote` device  
  - Configured with `shots=4096`, `optimization_level=3`, and `resilience_level=2` (TREX/ZNE error mitigation and gate twirling)  
  - Decodes Pauli-Z expectation values through the pretrained `IWAE` decoder and saves RGB/B&W metasurface images  

---

## Installation

Install all core dependencies via `requirements.txt`:

```bash
pip install -r requirements.txt
```

### Requirements
- Python ≥ 3.11 (required for PennyLane 0.45.1)  
- [PyTorch](https://pytorch.org/) & `torchvision`  
- [PennyLane](https://pennylane.ai/) (for quantum simulation)  
- [Qiskit IBM Runtime](https://github.com/Qiskit/qiskit-ibm-runtime) & `pennylane-qiskit` (optional, for `hardware_validation.py` — uncomment in `requirements.txt`)  
- NumPy, SciPy, Matplotlib, Pandas, OpenCV (`opencv-python`), Pillow
