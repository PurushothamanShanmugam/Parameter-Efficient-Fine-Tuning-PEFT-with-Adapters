import torch
import torch.nn as nn
from transformers import BertModel

from .adapters import Adapter
from .config import MODEL_NAME, BOTTLENECK_DIM


class BertWithAdapters(nn.Module):
    def __init__(self, num_labels=2):
        super().__init__()
        self.bert = BertModel.from_pretrained(MODEL_NAME)
        hidden_dim = self.bert.config.hidden_size

        for param in self.bert.parameters():
            param.requires_grad = False

        self.adapters = nn.ModuleList([
            Adapter(hidden_dim, BOTTLENECK_DIM)
            for _ in range(self.bert.config.num_hidden_layers)
        ])

        self.classifier = nn.Linear(hidden_dim, num_labels)

    def forward(self, input_ids, attention_mask, token_type_ids):
        embedding_output = self.bert.embeddings(
            input_ids=input_ids,
            token_type_ids=token_type_ids
        )

        hidden_states = embedding_output

        extended_attention_mask = self.bert.get_extended_attention_mask(
            attention_mask,
            input_ids.shape
        )

        for i, layer_module in enumerate(self.bert.encoder.layer):
            layer_outputs = layer_module(
                hidden_states,
                attention_mask=extended_attention_mask
            )
            hidden_states = layer_outputs[0]
            hidden_states = self.adapters[i](hidden_states)

        cls_output = hidden_states[:, 0, :]
        logits = self.classifier(cls_output)
        return logits