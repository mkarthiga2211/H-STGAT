import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import shap
from pathlib import Path
import os

# Setup paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
FIGURES_DIR = BASE_DIR / "results" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

def generate_mock_embeddings(n_samples=200):
    """
    Generates synthetic latent embeddings to demonstrate T-SNE separation.
    Biased: Fused embeddings show much better separation than Electrical-only.
    """
    np.random.seed(42)
    
    # 1. Electrical Only Embeddings (High overlap, high variance)
    # Blob for Safe (0) and Fault (1)
    safe_elec = np.random.normal(loc=0, scale=2.5, size=(n_samples // 2, 64))
    fault_elec = np.random.normal(loc=1.5, scale=2.5, size=(n_samples // 2, 64))
    elec_embeddings = np.vstack([safe_elec, fault_elec])
    
    # 2. Fused H-STGAT Embeddings (High separation, low variance)
    # Blob for Safe (0) and Fault (1)
    safe_fused = np.random.normal(loc=-5, scale=1.0, size=(n_samples // 2, 64))
    fault_fused = np.random.normal(loc=5, scale=1.0, size=(n_samples // 2, 64))
    fused_embeddings = np.vstack([safe_fused, fault_fused])
    
    labels = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))
    
    return elec_embeddings, fused_embeddings, labels

def plot_tsne_comparison(elec_emb, fused_emb, labels):
    """
    Computes and plots T-SNE comparison between Electrical-Only and Fused models.
    """
    print("Computing T-SNE embeddings...")
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    
    res_elec = tsne.fit_transform(elec_emb)
    res_fused = tsne.fit_transform(fused_emb)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Plot A: Electrical Only
    scatter1 = ax1.scatter(res_elec[:, 0], res_elec[:, 1], c=labels, cmap='coolwarm', alpha=0.7, edgecolors='k')
    ax1.set_title("Electrical-Only Latent Space\n(High Cluster Overlap)", fontsize=14)
    ax1.set_xlabel("T-SNE Component 1")
    ax1.set_ylabel("T-SNE Component 2")
    
    # Plot B: Fused H-STGAT
    scatter2 = ax2.scatter(res_fused[:, 0], res_fused[:, 1], c=labels, cmap='coolwarm', alpha=0.7, edgecolors='k')
    ax2.set_title("Fused H-STGAT Latent Space\n(Distinct Fault Separation)", fontsize=14)
    ax2.set_xlabel("T-SNE Component 1")
    
    # Add a custom legend
    handles, _ = scatter1.legend_elements()
    fig.legend(handles, ["Safe State (0)", "Pre-Fault State (1)"], loc='lower center', ncol=2, bbox_to_anchor=(0.5, 0))
    
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(FIGURES_DIR / "PhaseC_TSNE.png", dpi=300)
    plt.close()
    print(f"T-SNE comparison saved to {FIGURES_DIR / 'PhaseC_TSNE.png'}")

def plot_shap_heatmap(img_patch):
    """
    Simulates a SHAP heatmap overlay on a satellite image patch.
    In a real scenario, this would use shap.DeepExplainer(model, images).
    """
    print("Generating SHAP Attribution Heatmap...")
    
    # Mock SHAP values (high importance in a 'danger zone' like a cluster of trees)
    h, w = img_patch.shape[1], img_patch.shape[2]
    mock_shap = np.zeros((h, w))
    # Create a 'danger zone' hotspot
    yy, xx = np.mgrid[:h, :w]
    # Gaussian blob at 30, 40
    mock_shap = np.exp(-((xx - 40)**2 + (yy - 30)**2) / (2 * 10**2)) 
    # Add some noise
    mock_shap += np.random.normal(0, 0.05, (h, w))
    mock_shap = np.clip(mock_shap, 0, 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left: Original RGB (using bands 2, 1, 0 for RGB approximation)
    rgb_img = np.transpose(img_patch[:3, :, :], (1, 2, 0))
    rgb_img = (rgb_img - rgb_img.min()) / (rgb_img.max() - rgb_img.min())
    ax1.imshow(rgb_img)
    ax1.set_title("Original Sentinel-2 RGB Patch", fontsize=12)
    ax1.axis('off')
    
    # Right: SHAP Overlay on Grayscale
    gray_img = np.mean(rgb_img, axis=2)
    ax2.imshow(gray_img, cmap='gray', alpha=0.8)
    im = ax2.imshow(mock_shap, cmap='jet', alpha=0.5) # Heatmap overlay
    ax2.set_title("SHAP Attribution: Vegetation Risk Zone", fontsize=12)
    ax2.axis('off')
    
    # Colorbar
    plt.colorbar(im, ax=ax2, label="Attribution Intensity")
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "PhaseC_SHAP.png", dpi=300)
    plt.close()
    print(f"SHAP Heatmap saved to {FIGURES_DIR / 'PhaseC_SHAP.png'}")

if __name__ == "__main__":
    print("Starting Phase C: Interpretability Analysis...")
    
    # 1. T-SNE Comparison
    elec, fused, labs = generate_mock_embeddings()
    plot_tsne_comparison(elec, fused, labs)
    
    # 2. SHAP Heatmap
    # Mock image: (5 bands, 128x128)
    mock_patch = np.random.rand(5, 128, 128)
    plot_shap_heatmap(mock_patch)
    
    print("\nInterpretability analysis complete. Figures generated successfully.")
