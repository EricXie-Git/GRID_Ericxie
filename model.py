import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
from utils.History import HistoryEncoder

from module import GroupAttn, KMeansLayer, GeometricKMeansLayer, WeightedPooling, GraphEncoder, SelfAttn, PositionEmbedding

class GRID(nn.Module):
    def __init__(self, args):
        super(GRID, self).__init__()
        self.dim = args.dim
        self.user_num = args.user_num

        self.Embed = nn.Embedding(self.user_num, self.dim, padding_idx=0)
        self.GNN = GraphEncoder(args)

        if args.clustering:
            self.geometric_grouping = getattr(args, 'grouping_space', 'euclidean') != 'euclidean'
            self.fix_group_attention = getattr(args, 'fix_group_attention', False)
            self.Grouping = GeometricKMeansLayer(args) if self.geometric_grouping else KMeansLayer(args)
            self.GroupAttn = GroupAttn(args)
        else:
            self.Attn = SelfAttn(args.dim)

        self.Pooling = WeightedPooling(args)
        self.Predictor = nn.Linear(self.dim, self.user_num)
        self.reset_parameters()
        self.group_loss_weight = getattr(args, 'group_loss_weight', 0.0)
        if self.group_loss_weight > 0:
            if not args.clustering or not self.geometric_grouping:
                raise ValueError('Next-group prediction requires geometric grouping')
            self.GroupQuery = nn.Linear(self.dim, self.dim, bias=False)

        # 单独初始化历史分支，保持各组主干的初始权重和采样随机序列一致。
        self.History = None
        if getattr(args, 'history_graph', 'off') != 'off':
            with torch.random.fork_rng(devices=[]):
                self.History = HistoryEncoder(args)

    def reset_parameters(self):
        stdv = 1.0 / sqrt(self.dim)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def embed_users(self, ids, graph):
        initial_user = self.Embed.weight
        ids = ids.long()
        embeddings = F.embedding(ids, self.GNN(initial_user, graph))
        if self.History is not None:
            embeddings = self.History(initial_user, ids, embeddings)
        return embeddings

    def forward(self, args, cascade, cas_mask, previous_mask, graph, first_label=None, return_groups=False,
                return_structure=False):
        if return_structure and not getattr(self, 'geometric_grouping', False):
            raise ValueError('Group structure losses require geometric grouping')
        predict_groups = return_groups or first_label is not None
        if predict_groups and self.group_loss_weight <= 0:
            raise ValueError('Set group_loss_weight > 0 to enable next-group prediction')
        # 辅助群监督的目标用户也使用相同的融合方式，只有前缀用户参与分组。
        ids = cascade if first_label is None else torch.cat((cascade, first_label[:, None]), dim=1)
        embeddings = self.embed_users(ids, graph)
        casEmbed = embeddings[:, :cascade.size(1)]

        if args.clustering:
            if self.geometric_grouping:
                grouped = self.Grouping(casEmbed, cas_mask, return_centers=predict_groups, return_structure=return_structure)
                if return_structure:
                    grouped, structure_losses = grouped
                if predict_groups:
                    centers = grouped[3]
                casEmbed, cluster_mask, cluster_counts = grouped[:3]
            else:
                casEmbed, cluster_mask, cluster_counts = self.Grouping(casEmbed, cas_mask)
            # 池化使用有效群掩码，注意力需要相反的屏蔽掩码。原版行为单独保留作对照。
            pad_mask = ~cluster_mask if self.geometric_grouping or self.fix_group_attention else cluster_mask
            h_c = self.GroupAttn(casEmbed, pad_mask, cluster_counts)
            h = self.Pooling(h_c, cluster_mask, cluster_counts)
        else:
            h_c = self.Attn(casEmbed, casEmbed, casEmbed, cas_mask)
            seq_lens = (cascade != 0).sum(dim=1).clamp(min=1) - 1
            h = h_c[torch.arange(h_c.size(0), device=h_c.device), seq_lens, :]

        pred_users = self.Predictor(h) + previous_mask

        output = pred_users
        if predict_groups:
            # 最后一位是占位群。预测只依赖当前前缀的级联和群体表示。
            logits = (self.GroupQuery(h).unsqueeze(1) * h_c[:, :-1]).sum(dim=-1) / sqrt(self.dim)
            active = cluster_mask[:, :-1]
            logits = logits.masked_fill(~active, torch.finfo(logits.dtype).min)
            output = (pred_users, logits)
            if first_label is not None:
                with torch.no_grad():
                    next_users = embeddings[:, -1]
                    target = self.Grouping.next_group_targets(next_users, centers, active, first_label)
                output = (*output, target, cluster_counts[:, :-1].argmax(dim=1))
        return (output, structure_losses) if return_structure else output

