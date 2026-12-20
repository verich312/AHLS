import torch
import torch.nn as nn
from torch.nn import TransformerEncoderLayer
from .ptdec import DEC
from typing import List
from .components import InterpretableTransformerEncoder
from omegaconf import DictConfig
from ..base import BaseModel
from .group_cluster import HyBRiDConstructor_1, Masker,HyBRiDWeighter_1
import torch.nn.functional as F
import logging


def compute_divided_rrwp(data, mask, walk_length=8, threshold=0.3):

    batch_size, n_nodes, _ = data.shape
    device = data.device

    adj_list = []
    for b in range(batch_size):
        dt = data[b]
        # 稀疏转稠密
        edge_index = torch.column_stack(torch.where(dt > threshold)).T.contiguous()
        edge_weight = dt[edge_index[0], edge_index[1]]
        adj = torch.sparse_coo_tensor(edge_index, edge_weight, (n_nodes, n_nodes)).to_dense()


        deg = adj.sum(dim=1)
        deg_inv = 1.0 / deg
        deg_inv[deg_inv == float('inf')] = 0
        adj = adj * deg_inv.view(-1, 1)
        adj_list.append(adj)

    adj_batch = torch.stack(adj_list)

    shared_groups = torch.mm(mask.t(), mask)

    eye = torch.eye(n_nodes, device=device)


    intra_mask_base = (shared_groups > 0).float()


    inter_mask_base = (shared_groups == 0).float() * (1 - eye)


    intra_masks = intra_mask_base.unsqueeze(0).expand(batch_size, -1, -1)
    inter_masks = inter_mask_base.unsqueeze(0).expand(batch_size, -1, -1)


    P0 = torch.eye(n_nodes, device=device).unsqueeze(0).expand(batch_size, -1, -1)


    def compute_pe(P_start, adj, steps):
        pe_list = [P_start.unsqueeze(-1)]  # step 0
        out = P_start

        for _ in range(steps):
            out = torch.bmm(out, adj)
            pe_list.append(out.unsqueeze(-1))

        return torch.cat(pe_list[1:], dim=-1)


    intra_adj = adj_batch * intra_masks
    intra_pe = compute_pe(P0, intra_adj, 4)


    full_adj = adj_batch


    global_pe = compute_pe(P0, full_adj, 8)


    inter_pe = global_pe * inter_masks.unsqueeze(-1)

    return intra_pe, inter_pe


def extract_row_features_from_pe(intra_pe, inter_pe):

    intra_row_feat = torch.sum(intra_pe, dim=-1)
    inter_row_feat = torch.sum(inter_pe, dim=-1)
    return intra_row_feat, inter_row_feat


class TransPoolingEncoder(nn.Module):


    def __init__(self, input_feature_size, input_node_num, hidden_size, output_node_num, pooling=True, orthogonal=True,
                 freeze_center=False, project_assignment=True):
        super().__init__()
        self.transformer = InterpretableTransformerEncoder(d_model=input_feature_size, nhead=4,
                                                           dim_feedforward=hidden_size,
                                                           batch_first=True)

        self.pooling = pooling
        if pooling:
            encoder_hidden_size = 32
            self.encoder = nn.Sequential(
                nn.Linear(input_feature_size *
                          input_node_num, encoder_hidden_size),
                nn.LeakyReLU(),
                nn.Linear(encoder_hidden_size, encoder_hidden_size),
                nn.LeakyReLU(),
                nn.Linear(encoder_hidden_size,
                          input_feature_size * input_node_num),
            )
            self.dec = DEC(cluster_number=output_node_num, hidden_dimension=input_feature_size, encoder=self.encoder,
                           orthogonal=orthogonal, freeze_center=freeze_center, project_assignment=project_assignment)

    def is_pooling_enabled(self):
        return self.pooling

    def forward(self, x):
        x = self.transformer(x)
        if self.pooling:
            x, assignment = self.dec(x)
            return x, assignment
        return x, None

    def get_attention_weights(self):
        return self.transformer.get_attention_weights()

    def loss(self, assignment):
        return self.dec.loss(assignment)


class BrainNetworkTransformer(BaseModel):

    def __init__(self, config: DictConfig):

        super().__init__()

        self.attention_list = nn.ModuleList()
        # 原始特征维度
        forward_dim = config.dataset.node_sz
        self.logger = logging.getLogger(__name__)
        self.pos_encoding = config.model.pos_encoding
        self.pos_embed_dim = config.model.pos_embed_dim
        self.constructor = HyBRiDConstructor_1(n_hypers=config.model.n_heads, n_nodes=config.dataset.node_sz, hidden_size=config.dataset.node_sz)
        print(config.model.n_heads)
        self.weighter = HyBRiDWeighter_1(d_model=config.dataset.node_sz, hidden_size=config.dataset.node_sz, n_hypers=config.model.n_heads)
        if self.pos_encoding == 'identity':
            self.node_identity = nn.Parameter(torch.zeros(config.dataset.node_sz, config.model.pos_embed_dim), requires_grad=True)
            forward_dim = config.dataset.node_sz + config.model.pos_embed_dim
            nn.init.kaiming_normal_(self.node_identity)

        if self.pos_encoding == 'rrwp':

            forward_dim = config.dataset.node_sz * 3

        sizes = config.model.sizes
        sizes[0] = config.dataset.node_sz
        in_sizes = [config.dataset.node_sz] + sizes[:-1]
        self.size=sizes
        self.in_sizes = [config.dataset.node_sz] + sizes[:-1]
        do_pooling = config.model.pooling
        self.do_pooling = do_pooling

        for index, size in enumerate(sizes):
            self.attention_list.append(
                TransPoolingEncoder(input_feature_size=forward_dim,
                                    input_node_num=in_sizes[index],
                                    hidden_size=1024,
                                    output_node_num=size,
                                    pooling=do_pooling[index],
                                    orthogonal=config.model.orthogonal,
                                    freeze_center=config.model.freeze_center,
                                    project_assignment=config.model.project_assignment))


        self.dropout_input = nn.Dropout(0.1)
        
        self.dim_reduction = nn.Sequential(
            nn.Linear(forward_dim, 8),
            nn.LeakyReLU(),
            nn.Dropout(0.2)
        )
        self.linear=nn.Linear(8 * sizes[-1],config.model.n_heads)

        self.fc = nn.Sequential(
            nn.Linear(config.model.n_heads*2, 256),
            nn.LeakyReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 32),
            nn.LeakyReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 2)
        )

    def forward(self,
                time_seires: torch.tensor,
                node_feature: torch.tensor):



        bz, _, _, = node_feature.shape

        h, (mask, mask_logits_1,mask_logits) = self.constructor(node_feature)
        _, last = self.weighter(h)



        intra_pe, inter_pe = compute_divided_rrwp(node_feature, mask)


        intra_row_feat, inter_row_feat = extract_row_features_from_pe(intra_pe, inter_pe)

        if self.pos_encoding == 'identity':
            pos_emb = self.node_identity.expand(bz, *self.node_identity.shape)
            node_feature = torch.cat([node_feature, pos_emb], dim=-1)

        if self.pos_encoding == 'rrwp':

            node_feature = torch.cat([node_feature, intra_row_feat], dim=-1)
            node_feature = torch.cat([node_feature, inter_row_feat], dim=-1)

        assignments = []


        for atten in self.attention_list:
            node_feature, assignment = atten(node_feature)
            assignments.append(assignment)

        node_feature = self.dim_reduction(node_feature)

        node_feature = node_feature.reshape((bz, -1))
        node_feature = self.linear(node_feature)
        node_feature=torch.cat([node_feature,last],dim=-1)



        return self.fc(node_feature), mask, mask_logits_1

    def get_attention_weights(self):
        return [atten.get_attention_weights() for atten in self.attention_list]

    def get_cluster_centers(self) -> torch.Tensor:
        return self.dec.get_cluster_centers()

    def loss(self, assignments):
        decs = list(
            filter(lambda x: x.is_pooling_enabled(), self.attention_list))
        assignments = list(filter(lambda x: x is not None, assignments))
        loss_all = None

        for index, assignment in enumerate(assignments):
            if loss_all is None:
                loss_all = decs[index].loss(assignment)
            else:
                loss_all += decs[index].loss(assignment)
        return loss_all
