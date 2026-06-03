# src/models/transformer.py
import torch
import torch.nn as nn
import math
from .base_model import BaseModel

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:x.size(1), :].squeeze(1)
        return self.dropout(x)

class TransformerModel(BaseModel):
    def __init__(self, model_params, aux_weights):
        super().__init__(model_params, aux_weights)
        
        p = self.model_params
        self.input_embedding = nn.Linear(p['input_dim'], p['model_dim'])
        self.pos_encoder = PositionalEncoding(p['model_dim'], p['dropout'])
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=p['model_dim'], nhead=p['nhead'],
            dim_feedforward=p['dim_feedforward'], dropout=p['dropout'], batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=p['num_encoder_layers'])
        
        # Heads
        self.classification_head = nn.Linear(p['model_dim'], p['num_classes'])
        self.next_step_head = nn.Linear(p['model_dim'], p['input_dim'])
        self.masked_value_head = nn.Linear(p['model_dim'], p['input_dim'])

    def forward(self, masked_input, next_step_input, **kwargs):
        # Main forward pass for classification
        out_c = self.input_embedding(masked_input) * math.sqrt(self.model_params['model_dim'])
        out_c = self.pos_encoder(out_c)
        out_c = self.transformer_encoder(out_c)
        pooled_output = out_c[:, -1, :] # Use last time step for classification
        
        # Next step prediction pass
        out_n = self.input_embedding(next_step_input) * math.sqrt(self.model_params['model_dim'])
        out_n = self.pos_encoder(out_n)
        out_n = self.transformer_encoder(out_n)
        
        return {
            "classification": self.classification_head(pooled_output),
            "next_step": self.next_step_head(out_n),
            "masked_value": self.masked_value_head(out_c)
        }