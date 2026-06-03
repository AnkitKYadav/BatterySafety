# src/models/lstm.py
import torch.nn as nn
from .base_model import BaseModel

class LSTMModel(BaseModel):
    def __init__(self, model_params, aux_weights):
        super().__init__(model_params, aux_weights)
        p = self.model_params
        self.lstm = nn.LSTM(
            input_size=p['input_dim'], hidden_size=p['hidden_size'],
            num_layers=p['num_layers'], batch_first=True, dropout=p['dropout'])
        
        # Heads
        self.classification_head = nn.Linear(p['hidden_size'], p['num_classes'])
        self.next_step_head = nn.Linear(p['hidden_size'], p['input_dim'])
        self.masked_value_head = nn.Linear(p['hidden_size'], p['input_dim'])

    def forward(self, masked_input, next_step_input, **kwargs):
        # Main forward pass for classification
        out_c, (h_n_c, _) = self.lstm(masked_input)
        
        # Next step prediction pass
        out_n, _ = self.lstm(next_step_input)

        return {
            "classification": self.classification_head(h_n_c[-1]),
            "next_step": self.next_step_head(out_n),
            "masked_value": self.masked_value_head(out_c)
        }