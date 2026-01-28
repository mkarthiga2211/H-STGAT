import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GATv2Conv, GCNConv, SAGEConv
from torchvision.models import resnet18

class ImageEncoder(nn.Module):
    """
    CNN backbone to encode raw Satellite patches into feature vectors.
    Uses a lightweight ResNet18.
    """
    def __init__(self, embed_dim=512, in_channels=3):
        super(ImageEncoder, self).__init__()
        # Load standard ResNet
        backbone = resnet18(pretrained=True)
        
        # Modify first layer if in_channels is not 3
        if in_channels != 3:
            backbone.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            
        # Remove classification head (fc layer)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        # Projection head to ensure dimension matches graph expectation
        self.projection = nn.Linear(512, embed_dim)
        
    def forward(self, images):
        # images shape: (Batch, Channels=3, H, W) or (Batch, C=12, H, W)
        # Assuming we adapt/select 3 channels (RGB) for ResNet compatibility 
        # or modified the first conv layer if 12 channels needed. 
        # Here assuming standard RGB for simplicity.
        x = self.features(images) 
        x = torch.flatten(x, 1) # (Batch, 512)
        x = self.projection(x)
        return x

class HSTGAT(nn.Module):
    """
    Heterogeneous Spatio-Temporal Graph Attention Network.
    
    Flow:
    1. Image Encoder -> Satellite Embeddings
    2. HeteroGNN (Spatial) -> Update Bus States using Bus neighbors + Sat context
    3. Temporal Blocks -> Process sequence of Bus States
    4. Classifier -> Fault Probability
    """
    def __init__(self, bus_in_dim, sat_embed_dim, hidden_dim, out_dim=1, num_heads=4, sat_in_channels=3):
        super(HSTGAT, self).__init__()
        
        # 1. Feature Encoders
        self.image_encoder = ImageEncoder(embed_dim=sat_embed_dim, in_channels=sat_in_channels)
        self.bus_lin = nn.Linear(bus_in_dim, hidden_dim)
        self.sat_lin = nn.Linear(sat_embed_dim, hidden_dim)
        
        # 2. Cross-Modal Spatial Attention Bridge (HeteroConv)
        # 'Super-Node Fusion' happens here.
        # We define how different edge types process messages.
        self.hetero_conv1 = HeteroConv({
            # Bus <-> Bus: Standard Graph Attention (or GCN/SAGE)
            ('bus', 'physically_connected', 'bus'): GATv2Conv(hidden_dim, hidden_dim, heads=num_heads, add_self_loops=False),
            
            # Satellite -> Bus: The "Bridge". Bus attends to Satellite info.
            # This allows environmental context to flow into the electrical node.
            ('satellite', 'covers', 'bus'): GATv2Conv((hidden_dim, hidden_dim), hidden_dim, heads=num_heads, add_self_loops=False)
        }, aggr='sum')
        
        # Second layer for deeper spatial propagation
        self.hetero_conv2 = HeteroConv({
            ('bus', 'physically_connected', 'bus'): GATv2Conv(hidden_dim * num_heads, hidden_dim, heads=1, add_self_loops=False),
            # Source (satellite) is still hidden_dim, but target (bus) is now hidden_dim * num_heads
             ('satellite', 'covers', 'bus'): GATv2Conv((hidden_dim, hidden_dim * num_heads), hidden_dim, heads=1, add_self_loops=False)
        }, aggr='sum')

        # 3. Spatio-Temporal Block (Transformer Encoder)
        # Processes the sequence of spatial embeddings [Batch, Seq_Len, Hidden_Dim]
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=4, batch_first=True)
        self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # 4. Output Head
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, out_dim),
            nn.Sigmoid() # Probability 0-1
        )
        
    def forward(self, x_bus_dict, edge_index_dict, batch_size=None):
        """
        Forward pass handling potentially a single snapshot or batched graph.
        
        Args:
           x_bus_dict: Dictionary of node features {'bus': (N, F), 'satellite': (M, F_sat)}
           edge_index_dict: Dictionary of edge indices
        """
        x_bus = x_bus_dict['bus']
        x_sat = x_bus_dict['satellite']
        
        # Initial projection
        h_bus = self.bus_lin(x_bus)
        h_sat = self.sat_lin(x_sat)
        
        x_dict = {'bus': h_bus, 'satellite': h_sat}
        
        # --- Spatial GNN Layers ---
        # Layer 1
        h1_dict = self.hetero_conv1(x_dict, edge_index_dict)
        h1_bus = F.elu(h1_dict['bus'])
        h1_sat = h_sat # Satellite nodes don't necessarily update from bus in this direction
        
        # Layer 2
        x_dict_2 = {'bus': h1_bus, 'satellite': h1_sat}
        h2_dict = self.hetero_conv2(x_dict_2, edge_index_dict)
        h_spatial = h2_dict['bus'] # Final spatial embedding for buses (N, Hidden)
        
        # --- Temporal Processing ---
        # NOTE: If input is a snapshot, this is just 1 step. 
        # If training on sequences, we would reshape h_spatial into (Batch, Time, Hidden)
        # Here we assume standard node-level prediction for the snapshot.
        
        # Example for sequence handling (if we had temporal dimension):
        # h_spatial = h_spatial.view(batch_size, seq_len, -1)
        # h_temporal = self.temporal_transformer(h_spatial)
        # h_final = h_temporal[:, -1, :] # Take last timestep
        
        # For this implementation (Snapshot-based default):
        # We treat the Transformer as a feature refiner
        h_spatial_unsqueezed = h_spatial.unsqueeze(1) # (N, 1, Hidden)
        h_temporal = self.temporal_transformer(h_spatial_unsqueezed)
        h_final = h_temporal.squeeze(1)
        
        # Output
        out = self.head(h_final)
        
        return out
