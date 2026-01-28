import torch
import numpy as np
import pandas as pd
from torch_geometric.data import HeteroData

def build_hetero_graph(electrical_snapshot, satellite_embeddings, adjacency_matrix, bus_locations, sentinel_metadata):
    """
    Constructs a Heterogeneous Graph for a specific timeframe.
    
    Args:
        electrical_snapshot (pd.DataFrame or dict): Electrical features for 118 buses (P, Q, V, theta).
                                                    Shape: (118, Num_Features)
        satellite_embeddings (torch.Tensor): Feature vectors from Sentinel-2 patches. 
                                             Shape: (Num_Sat_Nodes, Embed_Dim)
        adjacency_matrix (np.ndarray): Connectivity between buses (118x118).
        bus_locations (pd.DataFrame): Lat/Lon for each bus.
        sentinel_metadata (list): Metadata defining bounds of satellite patches.
        
    Returns:
        HeteroData: PyG heterogeneous graph object.
    """
    data = HeteroData()

    # --- 1. Node Features ---
    # Bus Nodes assuming electrical_snapshot corresponds to 118 buses order
    # Helper to convert input to tensor
    if isinstance(electrical_snapshot, pd.DataFrame):
        bus_feats = torch.tensor(electrical_snapshot.values, dtype=torch.float)
    else:
        bus_feats = torch.tensor(electrical_snapshot, dtype=torch.float)
        
    data['bus'].x = bus_feats  # Shape: (118, Feat_Dim)
    data['bus'].num_nodes = bus_feats.shape[0]

    # Satellite Nodes (Super-Nodes)
    data['satellite'].x = satellite_embeddings # Shape: (Num_Patches, 512)
    data['satellite'].num_nodes = satellite_embeddings.shape[0]

    # --- 2. Topology (Bus <-> Bus) ---
    # Convert adjacency matrix to edge_index (COO format)
    rows, cols = np.where(adjacency_matrix > 0)
    edge_index_bus = torch.tensor([rows, cols], dtype=torch.long)
    
    data['bus', 'physically_connected', 'bus'].edge_index = edge_index_bus
    
    # --- 3. Cross-Modal Edges (Satellite -> Bus) ---
    # Logic: Connect satellite patch node to bus node if bus lat/lon is inside patch bounds
    sat_to_bus_src = []
    sat_to_bus_dst = []
    
    # Assuming sentinel_metadata is a list of dicts with 'id', 'bbox': [min_lon, min_lat, max_lon, max_lat]
    # Detailed spatial join
    for sat_idx, meta in enumerate(sentinel_metadata):
        bbox = meta.get('bbox') # [min_lon, min_lat, max_lon, max_lat]
        if bbox:
            min_lon, min_lat, max_lon, max_lat = bbox
            
            # Find buses within this bbox
            mask = (bus_locations['longitude'] >= min_lon) & \
                   (bus_locations['longitude'] <= max_lon) & \
                   (bus_locations['latitude'] >= min_lat) & \
                   (bus_locations['latitude'] <= max_lat)
                   
            bus_indices = bus_locations[mask].index.tolist()
            
            for bus_idx in bus_indices:
                sat_to_bus_src.append(sat_idx)
                sat_to_bus_dst.append(bus_idx)
                
    if sat_to_bus_src:
        edge_index_sat = torch.tensor([sat_to_bus_src, sat_to_bus_dst], dtype=torch.long)
    else:
        # Fallback empty edge index if no overlap found (avoids crash)
        edge_index_sat = torch.empty((2, 0), dtype=torch.long)
        
    data['satellite', 'covers', 'bus'].edge_index = edge_index_sat

    return data
