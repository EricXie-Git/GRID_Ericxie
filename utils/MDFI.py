"""借鉴 MDFI §4.1，在训练集 observed 上构建用户–级联加权图。"""

import math
from collections import Counter
from itertools import combinations

import torch
from torch import nn


def ppmi_edges(cascades, window):
    """每个窗口内用户和无序用户对各计一次，窗口不跨级联。"""
    user_counts, pair_counts = Counter(), Counter()
    total = 0
    for users in cascades:
        if not users:
            continue
        # 滑动步长为 1，短级联整体作为一个窗口。
        for start in range(max(1, len(users) - window + 1)):
            members = sorted(set(users[start:start + window]))
            user_counts.update(members)
            pair_counts.update(combinations(members, 2))
            total += 1

    for (u, v), count in pair_counts.items():
        ratio = count * total / (user_counts[u] * user_counts[v])
        if ratio > 1:
            yield u, v, math.log(ratio)


def build_graph(cascades, user_num, edges, window):
    """用户 ID 保持不变，级联节点从 user_num 开始编号。"""
    frequency = Counter()
    for users in cascades:
        frequency.update(set(users))
    degree = torch.zeros(user_num, dtype=torch.long)
    for user, count in frequency.items():
        degree[user] = count

    source, target, weights = [], [], []
    for i, users in enumerate(cascades):
        for user, count in Counter(users).items():
            weight = 1.0
            if edges in ('tfidf', 'both'):
                # TF 保留同一用户的重复参与。全覆盖用户的 IDF 截断至 0，避免负边。
                idf = math.log(len(cascades) / (1 + frequency[user]))
                if idf <= 0:
                    continue
                weight = count / len(users) * idf
            source.append(user)
            target.append(user_num + i)
            weights.append(weight)

    if edges in ('ppmi', 'both'):
        for u, v, weight in ppmi_edges(cascades, window):
            source.append(u)
            target.append(v)
            weights.append(weight)

    # 双向边和自环统一做 D^(-1/2) A D^(-1/2)，仅缓存稀疏矩阵。
    size = user_num + len(cascades)
    ends = torch.tensor([source, target], dtype=torch.long)
    values = torch.tensor(weights, dtype=torch.float32)
    nodes = torch.unique(ends)
    index = torch.cat((ends, ends.flip(0), nodes.expand(2, -1)), dim=1)
    values = torch.cat((values, values, torch.ones_like(nodes, dtype=values.dtype)))
    norm = values.new_zeros(size).scatter_add_(0, index[0], values).clamp_min(1).rsqrt()
    values = values * norm[index[0]] * norm[index[1]]
    matrix = torch.sparse_coo_tensor(index, values, (size, size)).coalesce()
    return matrix, degree


class MDFIEncoder(nn.Module):
    """复用 GRID 的用户初始向量，级联节点单独学习，两层 GCN 后只返回用户。"""

    def __init__(self, cascade_num, dim):
        super().__init__()
        self.cascade_embed = nn.Embedding(cascade_num, dim)
        nn.init.normal_(self.cascade_embed.weight, std=1 / math.sqrt(dim))
        self.layers = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(2))

    def forward(self, matrix, initial_user):
        x = torch.cat((initial_user, self.cascade_embed.weight), dim=0)
        for layer in self.layers:
            x = torch.relu(layer(torch.sparse.mm(matrix, x)))
        return x[:initial_user.size(0)]
