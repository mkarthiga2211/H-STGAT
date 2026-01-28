import torch
import numpy as np
import shap
import matplotlib.pyplot as plt
from typing import Dict, Any

class STGATExplainer:
    """
    Explainability wrapper for the Heterogeneous Spatio-Temporal GAT model.
    Uses SHAP (DeepExplainer or GradientExplainer) to attribute predictions
    back to satellite image pixels and grid features.
    """
    
    def __init__(self, model, background_data_loader=None):
        """
        Args:
            model (nn.Module): Trained HSTGAT model.
            background_data_loader: DataLoader providing background samples for DeepExplainer.
        """
        self.model = model.eval()
        self.device = next(model.parameters()).device
        
        # Determine background samples (DeepExplainer needs these to integrate over)
        if background_data_loader:
            background_batch = next(iter(background_data_loader))
            # Extract image tensors for SHAP baseline
            # Assuming the model has an 'image_encoder' part we want to explain
            # Note: Explaining the full heterogeneous graph is complex. 
            # We focus on the ImageEncoder part as requested for "Vegetation Encroachment".
            
            # Using random background if direct access to image data isn't straightforward
            # Ideally, pass a tensor of images here.
            pass

    def compute_image_shap_values(self, image_tensor):
        """
        Computes SHAP values specifically for the Image Encoder component.
        This answers: "Which part of the satellite patch caused the high fault risk?"
        """
        # Isolate the image encoder sub-module
        # We need a wrapper function because DeepExplainer expects a model that takes ONLY the image
        class ImageModelWrapper(torch.nn.Module):
            def __init__(self, full_model):
                super().__init__()
                self.encoder = full_model.image_encoder # Accessing CNN part
                self.head_dummy = torch.nn.Linear(512, 1) # Dummy head to mimic outcome
                
            def forward(self, x):
                feats = self.encoder(x)
                return self.head_dummy(feats) # Simplified for attribution flow
                
        # In a real scenario, we would explain the FULL flow. 
        # For this phase, we use GradientExplainer which is efficient for Images.
        target_layer = self.model.image_encoder
        
        # Prepare inputs
        inputs = image_tensor.to(self.device).requires_grad_(True)
        
        # Deep/Gradient Explainer
        # Since HeteroGNN is complex, we use GradientExplainer on the CNN part 
        # to approximate feature importance.
        e = shap.GradientExplainer(
            (target_layer, self.model.image_encoder.features[-1]), 
            inputs
        )
        
        shap_values = e.shap_values(inputs)
        return shap_values

    def plot_satellite_attribution(self, original_image, shap_values, save_path=None):
        """
        Overlays SHAP heatmap on the original satellite patch.
        
        Args:
            original_image (numpy array): Shape (H, W, C) or (C, H, W).
            shap_values (numpy array): Shape matching original_image.
        """
        # Normalize image for display if needed
        if original_image.shape[0] in [3, 12]: # Channel first
            disp_img = np.transpose(original_image, (1, 2, 0))
        else:
            disp_img = original_image
            
        # Select RGB channels if multispectral
        if disp_img.shape[-1] > 3:
            disp_img = disp_img[:, :, [2, 1, 0]] # RGB from Sentinel Bands
            
        disp_img = (disp_img - disp_img.min()) / (disp_img.max() - disp_img.min())

        # Plot
        shap.image_plot(shap_values, max_val=0.1, show=False)
        
        # Since shap.image_plot is a bit distinct, we manually overlay for custom control if needed
        # But shap's built-in is usually best.
        
        if save_path:
            plt.savefig(save_path)
            print(f"Explanation saved to {save_path}")
        else:
            plt.show()

# --- Example Usage (Pseudo-code) ---
if __name__ == "__main__":
    # Mock Model & Data
    print("Initializing Explainer...")
    # model = torch.load("checkpoints/model.pth")
    # explainer = STGATExplainer(model)
    # shap_vals = explainer.compute_image_shap_values(mock_image_batch)
    # explainer.plot_satellite_attribution(mock_image_batch[0], shap_vals[0])
