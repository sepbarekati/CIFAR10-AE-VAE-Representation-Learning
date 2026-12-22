# CIFAR-10 Representation Learning: Autoencoders, VAEs, and Zero-Shot Transfer

A PyTorch study comparing deterministic **Convolutional Autoencoders (AE)**, **Variational Autoencoders (VAE)**, and **Conditional VAEs (CVAE)** on a strict seen/unseen split of CIFAR-10, evaluated across pixel reconstruction, prior sampling, latent interpolation/traversals, and held-out attribute-based zero-shot classification.

---

## Repository Structure

```text
.
├── cifar10_ae_vae_assignment.ipynb   # Complete executable notebook (Part I + Part III)
├── cifar10_ae_vae_report.tex         # Full LaTeX source for academic report (Parts I, II-A, II-B, III)
├── cifar10_ae_vae_report.pdf         # Compiled 18-page PDF report
├── Report.tex / Report.pdf           # Submission report files
├── checkpoints/                      # Saved best model weights (.pt) & metrics (.json)
├── figures/                          # All generated plots (.png) and Part III morph demo (.gif)
├── .gitignore                        # Excludes raw CIFAR-10 data/, *.zip archives, and LaTeX temp files
└── README.md
```

> **Note:** The `data/` directory is excluded via `.gitignore` because `torchvision.datasets.CIFAR10(..., download=True)` fetches CIFAR-10 automatically on first run.

---

## Experimental Protocol & Split

To enforce a leakage-free zero-shot evaluation (`SEED = 42`):
- **Seen classes (`0–6`):** `airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`
  - **Training:** `31,500` images (`4,500` per seen class, with random horizontal flip augmentation)
  - **Validation:** `3,500` images (`500` per seen class, deterministic)
- **Held-out unseen classes (`7–9`):** `horse`, `ship`, `truck`
  - **Zero-Shot Test:** `3,000` images (`1,000` per unseen class), strictly excluded from AE/VAE training and Ridge semantic-mapper fitting.

---

## Key Results

### Part I — Vanilla AE vs. VAE (`hidden_channels=(32, 64, 128)`, `latent_dim=128`, 30 epochs)

| Model | Params | Best Val Objective | Unseen ZSL Acc | Macro F1 | Key Observation |
|---|---:|---:|---:|---:|---|
| **Vanilla AE** | 971,971 | **13.07** SSE (`0.00425` MSE) | 58.50% | 0.5677 | Sharp reconstructions, but $z \sim \mathcal{N}(0,I)$ decodes to grid noise and linear walks show double-exposure blending. |
| **VAE ($\beta: 0 \to 1$)** | 1,234,243 | **70.79** ELBO (`48.30` recon + `22.50` KL) | **62.37%** | **0.6088** | Blurrier reconstructions (`48/128` active dims), yet coherent prior samples, interpretable 1D latent axes, and stronger linear ZSL transfer. |

### Part III — Conditional VAE (`ConvCVAE`, `latent_dim=24`, `cond_emb_dim=32`, $\beta=0.25$)

- **Validation reconstruction SSE:** `40.66` (`val_kl = 38.13` nats, `670,067` parameters).
- **Disentanglement probe:** Linear 7-class probe accuracy on frozen latents drops from **48.69%** (unconditional VAE $\mu$) to **30.34%** (CVAE $z$), showing class identity is partially offloaded to the condition vector $y$.
- **Unseen structural projection & morphing:** Encodes unseen `horse`, `ship`, and `truck` images under neutral conditioning and decodes them across seen class priors (`figures/part3_cvae_morph_and_unseen.png`), accompanied by a 56-frame morphing loop (`figures/part3_cvae_morph_demo.gif`).

---

## Visual Highlights

| Vanilla AE vs. VAE Reconstructions & Prior Samples | Side-by-Side Latent Interpolation & 1D Traversals |
|---|---|
| ![VAE Reconstructions and Prior Samples](figures/part1_vae_reconstructions_and_samples.png) | ![AE vs VAE Latent Walk](figures/part1_vae_vs_ae_latent_walk.png) |

| Zero-Shot Confusion Matrix & AE vs. VAE Comparison | Part III Conditional Morphing Demo |
|---|---|
| ![VAE ZSL Comparison](figures/part1_vae_zsl_confusion_comparison.png) | ![CVAE Morph Demo](figures/part3_cvae_morph_demo.gif) |

---

## Running the Notebook

1. Install dependencies:
   ```bash
   pip install torch torchvision scikit-learn matplotlib pandas pillow torchinfo
   ```
2. Open and run `cifar10_ae_vae_assignment.ipynb` (GPU recommended; CPU also supported).
3. To recompile the LaTeX report:
   ```bash
   pdflatex cifar10_ae_vae_report.tex
   pdflatex cifar10_ae_vae_report.tex
   ```
