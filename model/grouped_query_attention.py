import torch
import torch.nn as nn
from torchtyping import TensorType

class GroupedQueryAttention(nn.Module):
    def __init__(self, model_dim: int, num_heads: int, num_kv_heads: int):
        super().__init__()
        torch.manual_seed(0)
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = model_dim // num_heads

        self.q_proj = nn.Linear(model_dim, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(model_dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(model_dim, num_kv_heads * self.head_dim, bias=False)
        self.output_proj = nn.Linear(num_heads * self.head_dim, model_dim, bias=False)

    def forward(self, x: TensorType[float]) -> TensorType[float]:
        B, T, D = x.shape

        # 1. Project x into Q, K, V using the projection layers
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)
        # 2. Reshape into heads: Q has num_heads, K and V have num_kv_heads
        Q = Q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)


        # 3. Expand K, V by repeating each KV head (num_heads // num_kv_heads) times
        num_queries_per_kv = self.num_heads // self.num_kv_heads
        K = K.repeat_interleave(num_queries_per_kv, dim=1)
        V = V.repeat_interleave(num_queries_per_kv, dim=1)

        # 4. Compute scaled dot-product attention with causal mask
        scale = math.sqrt(self.head_dim)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / scale
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        scores = scores.masked_fill(mask, float('-inf'))
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, V)


        # 5. Concatenate heads and apply output projection
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        out = self.output_proj(out)
        # 6. Return rounded output (decimals=4)
        return torch.round(out, decimals=4)
