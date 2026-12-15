"""用训练集的观测用户构建静态历史图，并融合社交表示与历史参与表示。"""

import json
import random

import torch
from torch import nn

from utils.MDFI import MDFIEncoder, build_graph


def shuffle_participants(cascades, rng):
    """成对交换两条级联独有的用户，保持每个用户的参与次数和每条级联的人数。"""
    groups = [set(users) for users in cascades]
    order = list(range(len(groups)))
    for _ in range(8):
        rng.shuffle(order)
        for i, j in zip(order[::2], order[1::2]):
            left, right = groups[i], groups[j]
            shared = left & right
            trade = sorted(left ^ right)
            rng.shuffle(trade)
            cut = len(left) - len(shared)
            groups[i] = shared.union(trade[:cut])
            groups[j] = shared.union(trade[cut:])
    return groups


def participation_matrix(cascades, user_num):
    """稀疏的 [级联数, 用户数] 参与矩阵，每条边权为两个端点度数乘积的平方根倒数。"""
    users = torch.tensor([u for group in cascades for u in sorted(group)], dtype=torch.long)
    sizes = torch.tensor([len(group) for group in cascades], dtype=torch.long)
    rows = torch.arange(len(cascades)).repeat_interleave(sizes)
    degrees = users.bincount(minlength=user_num)
    weights = (sizes[rows] * degrees[users]).float().rsqrt()
    matrix = torch.sparse_coo_tensor(torch.stack((rows, users)), weights,
                                     (len(cascades), user_num)).coalesce()
    return matrix, degrees


class HistoryEncoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.fusion = getattr(args, 'history_fusion', 'fixed')
        self.weight = getattr(args, 'history_weight', 1.0)
        # 只读完整 observed。MDFI 需要保留用户顺序和次数，旧二部图仍按级联去重。
        with open(args.cascade_path_train, encoding='utf-8') as f:
            cascades = [[u for u in row['observed'] if u != 0] for row in json.load(f)]
        if any(not isinstance(u, int) or not 0 < u < args.user_num for group in cascades for u in group):
            raise ValueError('History user IDs must be in [1, user_num)')
        self.mdfi = None
        if args.history_graph == 'mdfi':
            matrix, degree = build_graph(cascades, args.user_num, args.mdfi_edges, args.ppmi_window)
            self.mdfi = MDFIEncoder(len(cascades), args.dim)
        else:
            cascades = [set(users) for users in cascades]
            if args.history_graph == 'shuffled':
                cascades = shuffle_participants(cascades, random.Random(args.seed))
            matrix, degree = participation_matrix(cascades, args.user_num)

        # 训练、验证和测试共用一张图。只缓存图结构，用户向量随训练更新。
        self.register_buffer('matrix', matrix, persistent=False)
        self.register_buffer('degree', degree, persistent=False)
        if self.fusion != 'fixed':
            input_dim = 2 * args.dim + int(self.fusion == 'degree_gate')
            self.gate = nn.Sequential(
                nn.Linear(input_dim, args.dim),
                nn.ReLU(),
                nn.Linear(args.dim, 1),
                nn.Sigmoid()
            )

    def forward(self, initial_user, user_ids, social):
        if self.mdfi is None:
            cascades = torch.sparse.mm(self.matrix, initial_user)
            history = torch.sparse.mm(self.matrix.t(), cascades)[user_ids]
        else:
            history = self.mdfi(self.matrix, initial_user)[user_ids]

        # 两种编码均输出 [B, L, D]，无历史用户和 PAD 的历史项为零。
        if self.fusion == 'fixed':
            return social + self.weight * history

        features = [social, history]
        if self.fusion == 'degree_gate':
            # d 为参与过的训练级联数，log1p 压缩高活跃用户的计数范围。
            degree = self.degree[user_ids].to(history.dtype)
            features.append(degree.log1p().unsqueeze(-1))
        # 每个位置产生一个标量，在特征维上广播，输出仍为 [B, L, D]。
        weight = self.gate(torch.cat(features, dim=-1))
        return social + weight * history
