# src/models/base_model.py
import torch.nn as nn
import torch

class BaseModel(nn.Module):
    def __init__(self, model_params, aux_weights):
        super().__init__()
        self.model_params = model_params
        self.aux_weights = aux_weights
        self.classification_loss_fn = nn.CrossEntropyLoss()
        self.regression_loss_fn = nn.MSELoss()

    def compute_loss(self, outputs, batch):
        loss_c = self.classification_loss_fn(outputs['classification'], batch['label'])
        total_loss = loss_c
        aux_losses = {}
        
        if self.aux_weights.get('next_step', 0.0) > 0 and outputs.get('next_step') is not None:
            loss_n = self.regression_loss_fn(outputs['next_step'], batch['next_step_target'])
            total_loss += self.aux_weights['next_step'] * loss_n
            aux_losses['next_step_loss'] = loss_n.item()
            
        # --- DEFINITIVE FIX ---
        if self.aux_weights.get('masked_value', 0.0) > 0 and outputs.get('masked_value') is not None:
            batch_size = outputs['masked_value'].shape[0]
            total_masked_loss = 0.0
            
            # Loop through each item in the batch to calculate masked loss
            for i in range(batch_size):
                mask_indices = batch['mask_indices'][i]
                masked_target = batch['masked_target'][i]
                
                # Check if anything was masked for this sample
                if masked_target.shape[0] > 0:
                    output_masked_values = outputs['masked_value'][i][mask_indices]
                    total_masked_loss += self.regression_loss_fn(output_masked_values, masked_target)
            
            loss_m = total_masked_loss / batch_size if batch_size > 0 else 0.0
            total_loss += self.aux_weights['masked_value'] * loss_m
            if isinstance(loss_m, torch.Tensor):
                aux_losses['masked_value_loss'] = loss_m.item()

        return total_loss, loss_c.item(), aux_losses