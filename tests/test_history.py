"""静态历史图、融合开关和检查点的回归检查。"""

import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
from torch_geometric.data import Data

from config import parse_args
from dataLoader import CascadeData, create_cascade_collate_fn
from model import GRID
from utils.Checkpoint import save_checkpoint, load_checkpoint, snapshot_state
from utils.History import HistoryEncoder
from utils.MDFI import ppmi_edges


class HistoryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.args = args = parse_args(['--history_graph', 'real', '--deterministic_eval'])
        args.dim, args.user_num, args.gnn_layers = 8, 12, 1
        args.group_num, args.n_heads, args.max_len = 3, 2, 2
        self.path = Path(temp.name) / 'train.json'
        args.cascade_path_train = str(self.path)
        # 用户 2 位于 max_len 之外，11 只在标签中出现。
        self.rows = [dict(observed=users, label=[11]) for users in
                     ([1, 1, 2, 0], [1, 3], [4, 5], [6, 7], [6, 7])]
        self.path.write_text(json.dumps(self.rows))
        self.graph = Data(edge_index=torch.tensor([[1, 2], [2, 1]]))

    def test_observed_only_and_two_hops(self):
        encoder = HistoryEncoder(self.args)
        x = torch.eye(self.args.user_num, requires_grad=True)
        ids = torch.tensor([[1, 2, 0, 11]])
        social = torch.randn_like(x[ids])
        fused = encoder(x, ids, social)
        # 两条级联中用户 1 与用户 2、3 各共现一次，两个方向均按度归一化。
        expected = x[1] / 2 + (x[2] + x[3]) / (2 * 2 ** 0.5)
        torch.testing.assert_close(fused[0, 0], social[0, 0] + expected)
        torch.testing.assert_close(fused[0, 2:], social[0, 2:], rtol=0, atol=0)
        self.assertEqual(encoder.degree.tolist(), [0, 2, 1, 1, 1, 1, 2, 2, 0, 0, 0, 0])
        fused[0, 0].sum().backward()
        self.assertGreater(x.grad[2].abs().sum().item(), 0)
        self.assertFalse(x.grad[4:].any())

    def test_ppmi_counts_windows_not_repeated_users(self):
        # 窗口为 [1,1,2]、[1,2,3]、[4,5]。前两个窗口共享用户对 (1,2)。
        edges = {(u, v): w for u, v, w in ppmi_edges([[1, 1, 2, 3], [4, 5]], 3)}
        self.assertEqual(set(edges), {(1, 2), (1, 3), (2, 3), (4, 5)})
        self.assertAlmostEqual(edges[1, 2], math.log(1.5))
        self.assertAlmostEqual(edges[4, 5], math.log(3))
        self.assertFalse(list(ppmi_edges([[1, 2], [1, 3], [2, 3]], 2)))

    def test_mdfi_weights_and_isolated_users(self):
        args = self.args
        args.history_graph = 'mdfi'
        for edges in ('binary', 'tfidf', 'ppmi', 'both'):
            args.mdfi_edges = edges
            encoder = HistoryEncoder(args)
            graph = encoder.matrix.to_dense()
            torch.testing.assert_close(graph, graph.t())
            # 自环原始权重为 1，可通过归一化后的对角线还原原始边权。
            def weight(u, v):
                return (graph[u, v] / (graph[u, u] * graph[v, v]).sqrt()).item()
            tfidf = edges in ('tfidf', 'both')
            self.assertAlmostEqual(weight(1, args.user_num), 2 / 3 * math.log(5 / 3) if tfidf else 1, places=5)
            self.assertAlmostEqual(weight(2, args.user_num), math.log(5 / 2) / 3 if tfidf else 1, places=5)
            self.assertAlmostEqual(weight(1, 2), math.log(5 / 2) if edges in ('ppmi', 'both') else 0, places=5)
            self.assertFalse(graph[[0, 11]].any())
            ids = torch.tensor([[0, 11]])
            social = torch.randn(1, 2, args.dim)
            fused = encoder(torch.randn(args.user_num, args.dim), ids, social)
            torch.testing.assert_close(fused, social, rtol=0, atol=0)

    def test_mdfi_checkpoint_and_gradients(self):
        args = self.args
        args.history_graph, args.history_fusion = 'mdfi', 'degree_gate'
        args.fix_group_padding = args.fix_group_attention = True
        model = GRID(args).eval()
        ids = torch.tensor([[1, 0], [4, 5]])
        inputs = (args, ids, ids == 0, torch.zeros(2, args.user_num), self.graph)
        scores = model(*inputs)
        scores.square().sum().backward()
        for p in model.History.mdfi.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0)
        path = self.path.with_suffix('.pt')
        save_checkpoint(path, snapshot_state(model), args, 1, {})
        rebuilt = GRID(args).eval()
        load_checkpoint(path, rebuilt, args)
        torch.testing.assert_close(rebuilt(*inputs), scores)
        for key, value in [('fix_group_padding', False), ('fix_group_attention', False),
                           ('mdfi_edges', 'binary'), ('ppmi_window', 4)]:
            original = getattr(args, key)
            setattr(args, key, value)
            with self.assertRaisesRegex(ValueError, key):
                load_checkpoint(path, rebuilt, args)
            setattr(args, key, original)

    def test_shuffling_preserves_degrees(self):
        real = HistoryEncoder(self.args)
        self.args.history_graph = 'shuffled'
        shuffled, repeat = HistoryEncoder(self.args), HistoryEncoder(self.args)
        a, b, c = [model.matrix.to_dense() for model in (real, shuffled, repeat)]
        self.assertTrue(torch.equal(b, c))
        self.assertFalse(torch.equal(a, b))
        for dim in (0, 1):
            self.assertTrue(torch.equal((a > 0).sum(dim), (b > 0).sum(dim)))

    def test_degree_controls_gate_and_missing_history(self):
        # 4 和 6 的社交表示、两跳结果都相同，但分别参与 1、2 条级联。
        args = self.args
        x = torch.ones(args.user_num, args.dim)
        ids = torch.tensor([[4, 6, 0, 11]])
        social = torch.zeros_like(x[ids])
        for mode in ('gate', 'degree_gate'):
            args.history_fusion = mode
            encoder = HistoryEncoder(args)
            with torch.no_grad():
                for param in encoder.gate.parameters():
                    param.zero_()
                # 只保留最后一个输入特征到门控输出的路径。
                encoder.gate[0].weight[0, -1] = 1.0
                encoder.gate[2].weight[0, 0] = 1.0
            fused = encoder(x, ids, social)
            self.assertFalse(fused[0, 2:].any())
            if mode == 'gate':
                torch.testing.assert_close(fused[0, 0], fused[0, 1])
            else:
                torch.testing.assert_close(fused[0, 0], torch.full((args.dim,), 2 / 3))
                torch.testing.assert_close(fused[0, 1], torch.full((args.dim,), 3 / 4))

    def test_off_and_zero_weight_match_without_timestamps(self):
        args = self.args
        holdout = self.path.with_name('val.json')
        holdout.write_text(json.dumps([dict(observed=[1, 2, 11], label=[8])]))
        sample = CascadeData(args, holdout)[0]
        prefix = create_cascade_collate_fn(args.max_len)([sample])['observed']
        self.assertEqual(prefix.tolist(), [[1, 2]])
        args.history_weight = 0.0
        model = GRID(args).eval()
        args.history_graph = 'off'
        args.cascade_path_train = None
        original = GRID(args).eval()
        original.load_state_dict(model.state_dict())
        inputs = (args, prefix, prefix == 0, torch.zeros(1, args.user_num), self.graph)
        torch.testing.assert_close(model(*inputs), original(*inputs), rtol=0, atol=0)

    def test_history_with_group_supervision(self):
        args = self.args
        args.group_loss_weight, args.grouping_space = 0.1, 'euclidean_matched'
        args.history_fusion = 'degree_gate'
        model = GRID(args).eval()
        prefix = torch.tensor([[1, 3], [4, 2]])
        inputs = (args, prefix, prefix == 0, torch.zeros(2, args.user_num), self.graph)
        predictions, group_scores = model(*inputs, return_groups=True)
        for labels in [torch.tensor([2, 7]), torch.tensor([7, 9])]:
            scores, groups, *_ = model(*inputs, first_label=labels)
            torch.testing.assert_close(scores, predictions)
            torch.testing.assert_close(groups, group_scores)

    def test_shuffled_checkpoint_rebuilt(self):
        args = self.args
        args.history_graph, args.history_fusion = 'shuffled', 'degree_gate'
        model = GRID(args).eval()
        path = self.path.with_suffix('.pt')
        save_checkpoint(path, snapshot_state(model), args, 1, {})
        rebuilt = GRID(args).eval()
        load_checkpoint(path, rebuilt, args)
        ids = torch.tensor([[1, 3]])
        torch.testing.assert_close(rebuilt.embed_users(ids, self.graph), model.embed_users(ids, self.graph))
        args.history_fusion = 'gate'
        with self.assertRaisesRegex(ValueError, 'history_fusion'):
            load_checkpoint(path, rebuilt, args)
        args.history_fusion = 'degree_gate'
        args.seed += 1
        with self.assertRaisesRegex(ValueError, 'seed'):
            load_checkpoint(path, rebuilt, args)
