from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn



class Masker(nn.Module):
    def __init__(self, n_heads: int, n_nodes: int, feature_dim: int):
        super().__init__()
        self.mask = nn.Parameter(torch.Tensor(n_heads, n_nodes, 2))
        self.mask_x = nn.Linear(feature_dim, n_heads * n_nodes * 2)
        self.sigmod = nn.Sigmoid()
        self.relu=nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.fusion = nn.Linear(4, 2)
        self.n_heads=n_heads
        self.n_nodes=n_nodes
        nn.init.xavier_normal_(self.mask)
        nn.init.xavier_normal_(self.mask_x.weight)

    def forward(self, X: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        batch_size = X.size(0)
        """
                Outputs:
                    mask - [n_heads (n_hypers), n_nodes], node selection
                    mask_logits - [n_heads (n_hypers), n_nodes], logits of node selection probability
        """
        # 特征相关掩码
        mask_logits_x = self.mask_x(X)
        mask_logits_x=self.relu(mask_logits_x)
        mask_logits_x=self.dropout(mask_logits_x)
        mask_logits_x = mask_logits_x.view(batch_size, self.n_nodes, self.n_heads, self.n_nodes, 2)
        mask_logits_x = mask_logits_x.mean(dim=1)

        mask_logits = mask_logits_x.mean(dim=0)
        mask_logits = torch.log(F.softmax(mask_logits, dim=-1))
        mask = F.gumbel_softmax(mask_logits, tau=1, hard=True)[..., 1]
        return mask, mask_logits[..., 1],mask_logits


class HyBRiDConstructor_1(nn.Module):
    def __init__(self, n_hypers: int, n_nodes: int, hidden_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.mask = Masker(n_hypers, n_nodes, n_nodes)
        self.q_proj = nn.Linear(n_nodes, hidden_size, bias=False)
        self.k_proj = nn.Linear(n_nodes, hidden_size, bias=False)
        self.v_proj = nn.Linear(n_nodes, n_nodes, bias=False)
        self.query_score = nn.Linear(n_nodes, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, fixed_mask: Tensor = None) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor]]:
        if fixed_mask is None:
            mask, mask_logits_1, mask_logits = self.mask(x)
        else:
            mask = mask_logits_1 = mask_logits = fixed_mask

        # 各超边共享节点投影和两两相似度，在每条超边内部单独归一化。
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        scores = torch.bmm(q, k.transpose(1, 2)) * (q.size(-1) ** -0.5)
        excluded = mask == 0  # [超边数, 节点数]
        # 用有限最小值避免空超边的 softmax 产生 NaN。
        key_scores = scores[:, None].masked_fill(excluded[None, :, None, :], torch.finfo(scores.dtype).min)
        attention = F.softmax(key_scores, dim=-1)

        # 只汇聚超边内的查询节点，保留 Gumbel 掩码的梯度，并让空超边输出零。
        logits = self.query_score(x).transpose(1, 2)
        logits = logits.masked_fill(excluded[None], torch.finfo(logits.dtype).min)
        weights = F.softmax(logits, dim=-1) * mask.to(logits.dtype)

        # 先计算 (weights @ attention) @ V，避免为每条超边复制 V。
        node_weights = (weights.unsqueeze(-2) @ attention).squeeze(-2)
        h = torch.bmm(node_weights, v)
        return self.dropout(h), (mask, mask_logits_1, mask_logits)


class HyBRiDWeighter_1(nn.Module):
    def __init__(
        self, d_model: int, hidden_size: int, n_hypers: int, layer_norm_eps=1e-5
    ) -> None:
        super().__init__()
        self.dim_reduction = nn.Sequential(
            nn.LayerNorm(d_model, layer_norm_eps),
            nn.Linear(d_model, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, d_model),
            nn.LayerNorm(d_model, layer_norm_eps),
            nn.Linear(d_model, 1),
        )
        self.last = nn.Linear(n_hypers, 1)

    def forward(self, h: Tensor) -> tuple[Tensor, Tensor]:

        bs = h.size(0)
        h = self.dim_reduction(h)
        last = h.reshape((bs, -1))
        preds = self.last(last).squeeze()

        return preds, last


class HyBRiD(nn.Module):
    def __init__(self, n_hypers: int, hidden_size: int, n_nodes: int) -> None:
        super().__init__()
        self.constructor = HyBRiDConstructor_1(n_hypers=n_hypers, n_nodes=n_nodes, hidden_size=hidden_size)
        self.weighter = HyBRiDWeighter_1(
            d_model=n_nodes, hidden_size=hidden_size, n_hypers=n_hypers
        )

    def forward(self, x: Tensor,fixed_mask:Tensor=None) -> dict[str, Tensor]:


        h, (mask, mask_logits_1,mask_logits) = self.constructor(x, fixed_mask)
        preds, last = self.weighter(h)

        return {
            "preds": preds,
            "last": last.detach(),
            "mask": mask,
            "mask_logits": mask_logits_1,
            "mask_logits_total": mask_logits,
        }
