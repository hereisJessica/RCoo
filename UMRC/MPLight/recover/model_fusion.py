'''
LSTM结果及diff结果融合
融合模块，包含LSTM状态填充和融合注意力机制
'''
import torch
import torch.nn as nn

class LSTMStateFiller(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        output, _ = self.lstm(x)
        output = output[:, -1, :]
        return self.fc(output)

class FusionAttention(nn.Module):
    """
    输入:  [B, state_dim]
    输出:  [B, state_dim]
    """
    def __init__(self, state_dim, d_model=32, n_heads=4):
        super().__init__()
        self.q = nn.Linear(state_dim, d_model)
        self.k = nn.Linear(state_dim, d_model)
        self.v = nn.Linear(state_dim, d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.out = nn.Linear(d_model, state_dim)

    def forward(self, lstm_state, diff_state):
        q = self.q(lstm_state).unsqueeze(1)
        k = self.k(diff_state).unsqueeze(1)
        v = self.v(diff_state).unsqueeze(1)
        attn_out, _ = self.attn(q, k, v)
        return self.out(attn_out.squeeze(1))