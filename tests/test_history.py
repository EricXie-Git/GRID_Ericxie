"""历史参与图的时间边界、保度打乱和 GRID 接入回归测试。"""

import json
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


class HistoryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.args = args = parse_args(['--history_graph', 'real', '--deterministic_eval'])
        args.dim, args.user_num, args.gnn_layers = 8, 12, 1
        args.group_num, args.n_heads, args.max_len = 3, 2, 2
        args.cascade_path_train = str(Path(temp.name) / 'train.json')
        self.rows = [dict(observed=[u], label=[v], observed_timestamp=[t - 1], label_timestamp=[t])
                     for u, v, t in [(1, 2, 4), (1, 3, 8), (4, 5, 8), (6, 7, 13), (2, 8, 15)]]
        Path(args.cascade_path_train).write_text(json.dumps(self.rows))

    def test_two_hops_strict_time_and_gradient(self):
        encoder = HistoryEncoder(self.args)
        x = torch.eye(self.args.user_num, requires_grad=True)
        ids = torch.tensor([[1, 0, 9]] * 3)
        h = encoder(x, ids, [4, 8, 9])
        # 恰好在 4 结束的级联到下一时刻才能使用。在 8 同时结束的两条也如此。
        self.assertEqual(encoder.end_times, [4, 8, 13, 15])
        self.assertFalse(h[0].any())
        torch.testing.assert_close(h[1, 0], (x[1] + x[2]) / 2)
        expected = x[1] / 2 + (x[2] + x[3]) / (2 * 2 ** 0.5)
        torch.testing.assert_close(h[2, 0], expected)
        self.assertFalse(h[:, 1:].any())
        h[1, 0].sum().backward()
        torch.testing.assert_close(x.grad[2], torch.full_like(x[2], 0.5))
        self.assertFalse(x.grad[3:].any())

    def test_shuffling_preserves_degrees_at_each_cutoff(self):
        real = HistoryEncoder(self.args)
        self.args.history_graph = 'shuffled'
        shuffled, repeat = HistoryEncoder(self.args), HistoryEncoder(self.args)
        changed = False
        self.assertEqual(real.end_times, shuffled.end_times)
        for i in range(len(real.end_times)):
            a, b, c = [getattr(model, f'graph_{i}').to_dense() for model in (real, shuffled, repeat)]
            self.assertTrue(torch.equal(b, c))
            for dim in (0, 1):
                self.assertTrue(torch.equal((a > 0).sum(dim), (b > 0).sum(dim)))
            changed |= not torch.equal(a, b)
        self.assertTrue(changed)

    def test_loader_cutoff_and_original_output(self):
        holdout = Path(self.args.cascade_path_train).with_name('val.json')
        row = dict(observed=[1, 2, 3], label=[11], observed_timestamp=[2, 8, 16])
        holdout.write_text(json.dumps([row]))
        sample = CascadeData(self.args, holdout)[0]
        batch = create_cascade_collate_fn(2)([sample])
        self.assertEqual(batch['history_times'], [8])
        model = GRID(self.args).eval()
        graph = Data(edge_index=torch.tensor([[1, 2], [2, 1]]))
        prefix = batch['observed']
        mask = torch.zeros(1, self.args.user_num)
        args = self.args
        args.history_graph = 'off'
        original = GRID(args).eval()
        original.load_state_dict(model.state_dict())
        expected = original(args, prefix, prefix == 0, mask, graph)
        # 空历史以及权重为零都应精确还原相同权重下的 GRID。
        for t, w in [(4, 1.0), (20, 0.0)]:
            model.History.weight = w
            actual = model(args, prefix, prefix == 0, mask, graph, history_times=[t])
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertIsNone(original.History)
        holdout.write_text(json.dumps([{'observed': [1], 'label': [11]}]))
        self.assertNotIn('history_time', CascadeData(args, holdout)[0])
        args.history_graph = 'real'
        with self.assertRaisesRegex(ValueError, 'observed_timestamp'):
            CascadeData(args, holdout)

    def test_history_with_group_supervision(self):
        args = self.args
        args.group_loss_weight, args.grouping_space = 0.1, 'euclidean_matched'
        model = GRID(args).eval()
        graph = Data(edge_index=torch.tensor([[1, 2], [2, 1]]))
        prefix = torch.tensor([[1, 3], [4, 2]])
        inputs = (args, prefix, prefix == 0, torch.zeros(2, args.user_num), graph)
        predictions, group_scores = model(*inputs, return_groups=True, history_times=[8, 16])
        for labels in [torch.tensor([2, 7]), torch.tensor([7, 9])]:
            scores, groups, *_ = model(*inputs, first_label=labels, history_times=[8, 16])
            torch.testing.assert_close(scores, predictions)
            torch.testing.assert_close(groups, group_scores)

    def test_shuffled_checkpoint_rebuilt(self):
        args = self.args
        args.history_graph = 'shuffled'
        model = GRID(args)
        path = Path(args.cascade_path_train).with_suffix('.pt')
        save_checkpoint(path, snapshot_state(model), args, 1, {})
        rebuilt = GRID(args)
        load_checkpoint(path, rebuilt, args)
        ids = torch.tensor([[1, 3]])
        torch.testing.assert_close(rebuilt.History(rebuilt.Embed.weight, ids, [16]),
                                   model.History(model.Embed.weight, ids, [16]))
        args.seed += 1
        with self.assertRaisesRegex(ValueError, 'seed'):
            load_checkpoint(path, rebuilt, args)
