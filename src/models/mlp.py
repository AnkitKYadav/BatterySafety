# src/models/mlp.py
import torch.nn as nn
from .base_model import BaseModel

class MLPModel(BaseModel):
    def __init__(self, model_params, aux_weights):
        super().__init__(model_params, aux_weights)
        p = self.model_params
        
        layers = []
        input_dim = p['input_dim']
        for hidden_dim in p['hidden_dims']:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p['dropout']))
            input_dim = hidden_dim
            
        self.network = nn.Sequential(*layers)
        self.flatten = nn.Flatten()
        
        # Only has a classification head
        self.classification_head = nn.Linear(input_dim, p['num_classes'])
        
    def forward(self, input_window, **kwargs):
        # MLP operates on the original, unmasked window and flattens it
        x = self.flatten(input_window)
        x = self.network(x)
        
        # The MLP only performs classification
        return {
            "classification": self.classification_head(x),
            "next_step": None, # No auxiliary outputs
            "masked_value": None
        }

    def compute_loss(self, outputs, batch):
        # Override the base loss function to only compute classification loss
        loss_c = self.classification_loss_fn(outputs['classification'], batch['label'])
        return loss_c, loss_c.item(), {}