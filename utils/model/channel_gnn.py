import torch
from torch import nn


class ChannelSensitivityGNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, steps, context_dim=2):
        super().__init__()
        self.steps = max(1, int(steps))
        self.context_dim = max(1, int(context_dim))
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.message_mlp = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.jump_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2 + self.context_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.keep_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.bit_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.protect_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, node_features, edge_index, edge_weight, node_context):
        h0 = torch.relu(self.input_proj(node_features))
        h = h0
        gate_history = []
        if node_context.ndim == 1:
            node_context = node_context.unsqueeze(1)

        if edge_index.numel() == 0:
            keep_pred = torch.sigmoid(self.keep_head(self.norm(h))).squeeze(1)
            bit_pred = torch.sigmoid(self.bit_head(self.norm(h))).squeeze(1)
            protect_pred = torch.sigmoid(self.protect_head(self.norm(h))).squeeze(1)
            gates = torch.zeros_like(keep_pred)
            return keep_pred, bit_pred, protect_pred, gates

        src, dst = edge_index
        edge_weight = edge_weight.view(-1, 1)

        for _ in range(self.steps):
            messages = torch.zeros_like(h)
            norm = torch.zeros(h.size(0), 1, device=h.device, dtype=h.dtype)

            edge_inputs = torch.cat([h[src], edge_weight], dim=1)
            edge_messages = self.message_mlp(edge_inputs) * edge_weight

            messages.index_add_(0, dst, edge_messages)
            norm.index_add_(0, dst, edge_weight)
            messages = messages / norm.clamp_min(1.0)

            propagated = self.update_mlp(torch.cat([h, messages], dim=1))
            gate_inputs = torch.cat([h0, propagated, node_context], dim=1)
            gate = torch.sigmoid(self.jump_gate(gate_inputs))
            h = gate * h0 + (1.0 - gate) * propagated
            h = self.norm(h)
            gate_history.append(gate.squeeze(1))

        keep_pred = torch.sigmoid(self.keep_head(h)).squeeze(1)
        bit_pred = torch.sigmoid(self.bit_head(h)).squeeze(1)
        protect_pred = torch.sigmoid(self.protect_head(h)).squeeze(1)
        mean_gate = torch.stack(gate_history, dim=0).mean(dim=0) if gate_history else torch.zeros_like(keep_pred)
        return keep_pred, bit_pred, protect_pred, mean_gate
