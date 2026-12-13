"""从已结束的训练级联提取用户的历史参与表示。"""

from bisect import bisect_left, bisect_right
from collections import defaultdict
import json
import math
import random

import torch
from torch import nn


def cascade_times(record, field):
    values = record.get(field + '_timestamp')
    if (not values or len(values) != len(record[field]) or
            not all(isinstance(t, (int, float)) and math.isfinite(t) for t in values) or
            any(a > b for a, b in zip(values, values[1:]))):
        raise ValueError(f'History graph requires ordered {field}_timestamp matching {field}')
    return values


def prediction_time(record, max_len):
    # GRID 截断时只取前 max_len 个用户，时间边界也取同一前缀。
    times = cascade_times(record, 'observed')
    return times[min(len(times), max_len) - 1]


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
    sizes = torch.tensor([len(group) for group in cascades])
    rows = torch.arange(len(cascades)).repeat_interleave(sizes)
    degrees = users.bincount(minlength=user_num)
    weights = (sizes[rows] * degrees[users]).float().rsqrt()
    return torch.sparse_coo_tensor(torch.stack((rows, users)), weights,
                                   (len(cascades), user_num)).coalesce()


class HistoryEncoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.weight = args.history_weight
        with open(args.cascade_path_train, encoding='utf-8') as f:
            records = json.load(f)
        completed = []
        for row in records:
            observed = cascade_times(row, 'observed')
            labels = cascade_times(row, 'label')
            if observed[-1] > labels[0]:
                raise ValueError('History graph requires labels at or after the observed prefix')
            users = set(row['observed'] + row['label'])
            if any(not isinstance(u, int) or not 0 < u < args.user_num for u in users):
                raise ValueError('History user IDs must be in [1, user_num)')
            completed.append((labels[-1], users))
        completed.sort(key=lambda item: item[0])
        end_times = [end for end, _ in completed]
        participants = [users for _, users in completed]

        # 同时结束的级联合并进同一张图。各时间段只缓存边，用户向量随训练实时更新。
        self.end_times = []
        rng = random.Random(args.seed)
        if completed:
            block_size = math.ceil(len(completed) / args.history_blocks)
            for start in range(0, len(completed), block_size):
                end = end_times[min(start + block_size, len(completed)) - 1]
                if self.end_times and end == self.end_times[-1]:
                    continue
                groups = participants[:bisect_right(end_times, end)]
                if args.history_graph == 'shuffled':
                    groups = shuffle_participants(groups, rng)
                matrix = participation_matrix(groups, args.user_num)
                # 随模型迁移到设备；读检查点时由同一训练文件和种子重建。
                self.register_buffer(f'graph_{len(self.end_times)}', matrix, persistent=False)
                self.end_times.append(end)

    def forward(self, initial_user, user_ids, times):
        if times is None or len(times) != user_ids.size(0):
            raise ValueError('History graph requires one visible prefix timestamp per sample')
        history = initial_user.new_zeros((*user_ids.shape, initial_user.size(1)))
        by_graph = defaultdict(list)
        for row, time in enumerate(times):
            graph_id = bisect_left(self.end_times, time) - 1
            if graph_id >= 0:
                by_graph[graph_id].append(row)
        for graph_id, rows in by_graph.items():
            matrix = getattr(self, f'graph_{graph_id}')
            # 用户 → 级联 → 用户。无历史用户及 PAD 对应全零列，历史项自然为零。
            cascade_embeddings = torch.sparse.mm(matrix, initial_user)
            users = torch.sparse.mm(matrix.t(), cascade_embeddings)
            history[rows] = users[user_ids[rows]]
        return self.weight * history
