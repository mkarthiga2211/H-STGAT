import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch_geometric.data import HeteroData
import pandas as pd
from pathlib import Path
import sys

# Add project root to path
BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR))

# Assuming standard band names for Sentinel-2
SPECTRAL_BANDS = ['Red', 'Green', 'Blue', 'NIR', 'SWIR']

def plot_topology_overlay(data: HeteroData, bus_coords: pd.DataFrame, sentinel_img: np.ndarray, save_path="Figure_PhaseA_Topology.png"):
    """
    Overlays the electrical grid and the 'Super-Node' fusion edges on a satellite image.
    """
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # 1. Display Sentinel-2 Background
    # Convert from (C, H, W) to (H, W, C) if necessary and scale to [0, 1]
    if sentinel_img.shape[0] in [3, 12]:
        img_to_show = np.transpose(sentinel_img[:3, :, :], (1, 2, 0)) # Take first 3 bands for RGB
    else:
        img_to_show = sentinel_img[:, :, :3]
        
    img_to_show = (img_to_show - img_to_show.min()) / (img_to_show.max() - img_to_show.min())
    
    # Get image bounds (simplified mapping for synthetic data visualization)
    h, w, _ = img_to_show.shape
    ax.imshow(img_to_show, extent=[bus_coords['longitude'].min() - 0.1, bus_coords['longitude'].max() + 0.1, 
                                   bus_coords['latitude'].min() - 0.1, bus_coords['latitude'].max() + 0.1])

    # 2. Plot Physical Transmission Lines
    edge_index_bus = data['bus', 'physically_connected', 'bus'].edge_index
    for i in range(edge_index_bus.shape[1]):
        u, v = edge_index_bus[0, i].item(), edge_index_bus[1, i].item()
        coord_u = bus_coords.iloc[u]
        coord_v = bus_coords.iloc[v]
        ax.plot([coord_u['longitude'], coord_v['longitude']], 
                [coord_u['latitude'], coord_v['latitude']], 
                color='white', alpha=0.6, linewidth=1.5, zorder=2)

    # 3. Plot Bus Nodes
    ax.scatter(bus_coords['longitude'], bus_coords['latitude'], 
               color='red', s=30, label='Electrical Bus', edgecolors='black', zorder=4)

    # 4. Plot Satellite-to-Bus 'Fusion' Edges
    sat_center_lon = bus_coords['longitude'].mean()
    sat_center_lat = bus_coords['latitude'].mean()
    
    edge_index_sat = data['satellite', 'covers', 'bus'].edge_index
    for i in range(edge_index_sat.shape[1]):
        _, bus_idx = edge_index_sat[0, i].item(), edge_index_sat[1, i].item()
        bus_coord = bus_coords.iloc[bus_idx]
        
        # Dashed, cyan 'glowing' lines
        ax.plot([sat_center_lon, bus_coord['longitude']], 
                [sat_center_lat, bus_coord['latitude']], 
                color='cyan', linestyle='--', alpha=0.3, linewidth=1, zorder=3)

    ax.set_title("Phase A: Satellite-Grid Heterogeneous Connectivity Map", fontsize=16)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend()
    
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Topology Overlay saved to {save_path}")

def plot_spectral_attention(model, data: HeteroData, images: torch.Tensor, critical_bus_ids: list, save_path="Figure_PhaseA_Heatmap.png"):
    """
    Computes gradients of the Fault Probability w.r.t satellite spectral inputs
    to visualize band importance.
    """
    model.eval()
    images.requires_grad = True
    
    # Forward pass
    # Note: We simulate a state where the model processes the graph + raw images
    # Output shape: [Num_Buses, 1]
    output = model({'bus': data['bus'].x, 'satellite': model.image_encoder(images)}, data.edge_index_dict)
    
    # Focus on the 'Fault' probability of critical buses
    target_probs = output[critical_bus_ids].sum()
    
    # Compute Gradients
    gradients = torch.autograd.grad(target_probs, images)[0] # Shape: [Batch, Channels, H, W]
    
    # Aggregate gradient intensity per spectral band
    # Average absolute gradient over space (H, W) and batch
    spectral_importance = torch.abs(gradients).mean(dim=(0, 2, 3)).detach().cpu().numpy()
    
    # Map to heatmap format [Buses x Bands]
    # For demonstration, we'll show localized importance if batching was per-bus
    # Since images are shared in this architecture, we show a general band importance heatmap
    heatmap_data = np.tile(spectral_importance, (len(critical_bus_ids), 1))
    
    plt.figure(figsize=(10, 6))
    sns.heatmap(heatmap_data, xticklabels=SPECTRAL_BANDS[:len(spectral_importance)], 
                yticklabels=[f"Bus {i}" for i in critical_bus_ids], 
                cmap="YlGnBu", annot=True, fmt=".4f")
    
    plt.title("Phase A: Cross-Modal Spectral Attention Heatmap", fontsize=14)
    plt.xlabel("Spectral Bands")
    plt.ylabel("Monitored Bus IDs")
    
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Spectral Attention Heatmap saved to {save_path}")

if __name__ == "__main__":
    from src.obj1_fault_prediction.stgat_model import HSTGAT
    from src.obj1_fault_prediction.graph_builder import build_hetero_graph
    
    # 1. Setup Mock Data for Visual Checklist
    num_buses = 118
    bus_coords = pd.DataFrame({
        'longitude': np.random.uniform(-121, -119, num_buses),
        'latitude': np.random.uniform(36, 38, num_buses)
    })
    
    adj = np.random.randint(0, 2, (num_buses, num_buses))
    np.fill_diagonal(adj, 0)
    
    sat_emb = torch.randn(1, 512)
    meta = [{'bbox': [-121.1, 35.9, -118.9, 38.1]}]
    bus_feat = torch.randn(num_buses, 4)
    
    data = build_hetero_graph(bus_feat, sat_emb, adj, bus_coords, meta)
    
    # 2. Load Sample Image
    mock_image = torch.randn(1, 5, 128, 128) # 5 Bands (RGB + NIR + SWIR)
    
    # 3. Initialize Model
    model = HSTGAT(bus_in_dim=4, sat_embed_dim=512, hidden_dim=64, sat_in_channels=5)
    
    # 4. Generate Visualizations
    plot_topology_overlay(data, bus_coords, mock_image[0].numpy())
    
    critical_indices = [12, 45, 88, 110]
    plot_spectral_attention(model, data, mock_image, critical_indices)
