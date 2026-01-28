import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv
from torchvision.models import resnet18

class CNNLSTM_Fusion(nn.Module):
    """
    Baseline 1: Multimodal Fusion without Graph Topology.
    CNN processes Image -> LSTM processes Time-Series -> Concatenation -> MLP.
    """
    def __init__(self, bus_feat_dim, img_embed_dim=512, hidden_dim=128):
        super(CNNLSTM_Fusion, self).__init__()
        
        # Branch 1: Image (ResNet)
        self.cnn_backbone = resnet18(pretrained=True)
        self.cnn_backbone.fc = nn.Identity() # Output 512
        self.img_proj = nn.Linear(512, img_embed_dim)
        
        # Branch 2: Time-Series (LSTM)
        # Assuming input is (Batch, Seq_Len, Features)
        self.lstm = nn.LSTM(input_size=bus_feat_dim, hidden_size=hidden_dim, batch_first=True)
        
        # Fusion Head
        self.head = nn.Sequential(
            nn.Linear(img_embed_dim + hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x_ts, x_images):
        # x_ts: (Batch, Seq_Len, Bus_Feats)
        # x_images: (Batch, C, H, W)
        
        # Branch 1
        img_vect = self.cnn_backbone(x_images)
        img_emb = self.img_proj(img_vect)
        
        # Branch 2
        lstm_out, (hn, cn) = self.lstm(x_ts)
        ts_emb = hn[-1] # Take last hidden state
        
        # Fusion
        combined = torch.cat((ts_emb, img_emb), dim=1)
        return self.head(combined)

class VanillaSTGAT(nn.Module):
    """
    Baseline 2: Ablation Study (No Satellite Data).
    Only processes Electrical Graph. Proves need for cross-modal data.
    """
    def __init__(self, in_channels, hidden_channels, out_channels=1, heads=4):
        super(VanillaSTGAT, self).__init__()
        
        self.conv1 = GATv2Conv(in_channels, hidden_channels, heads=heads)
        self.conv2 = GATv2Conv(hidden_channels * heads, hidden_channels, heads=1)
        
        self.head = nn.Sequential(
            nn.Linear(hidden_channels, 64),
            nn.ReLU(),
            nn.Linear(64, out_channels),
            nn.Sigmoid()
        )

    def forward(self, x, edge_index):
        # x: (Num_Nodes, Feats)
        x = self.conv1(x, edge_index)
        x = torch.relu(x)
        x = self.conv2(x, edge_index)
        
        # For graph classification/prediction
        # This baseline assumes node-level prediction matching H-STGAT
        return self.head(x)

class StandardTransformer(nn.Module):
    """
    Baseline 3: Pure Transformer (No Graph).
    Treats all nodes as a sequence, ignoring physical topology.
    """
    def __init__(self, input_dim, hidden_dim=128, n_layers=2):
        super(StandardTransformer, self).__init__()
        
        self.embedding = nn.Linear(input_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # x: (Batch, Num_Nodes, Feats)
        x_emb = self.embedding(x)
        trans_out = self.transformer(x_emb)
        # Predict for each node in sequence
        return self.head(trans_out)
