"""GRID 小图回归检查，不运行真实数据集实验。"""

import contextlib
import copy
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch_geometric.data import Data

import main
from config import parse_args
from dataLoader import batch_process
from model import GRID
from module import Combined_Loss, GroupTrm, KMeansLayer
from utils.Checkpoint import snapshot_state, save_checkpoint, load_checkpoint
from utils.Optim import build_optimizer


class GridTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(21)
        self.args = SimpleNamespace(dim=16, user_num=15, dropout=0.0, clustering=True,
                                    group_num=4, n_heads=4, max_len=8, gnn_type='lightgcn',
                                    gnn_layers=2, bpr_margin=0.5, dataset='toy', device='cpu',
                                    deterministic_eval=True, metric_k=[3, 5], n_warmup_steps=0,
                                    max_epochs=2, best_score=0.0, print_steps=10,
                                    selection_split='val', patience=2, save_checkpoint=True)
        self.batch = {'observed': torch.tensor([[1, 2, 3, 0], [4, 5, 6, 7]]),
                      'labels': torch.tensor([[8, 9], [9, 10]]), 'label_count': torch.tensor([2, 2]),
                      'negative_samples': torch.tensor([[11, 12], [12, 13]]), 'neg_count': torch.tensor([2, 2])}
        source = torch.arange(1, 15)
        target = source.roll(1)
        self.graph = Data(edge_index=torch.stack((torch.cat((source, target)),
                                                 torch.cat((target, source)))), num_nodes=15)

    def test_original_config_and_removed_flags(self):
        args = parse_args([])
        self.assertEqual(args.gnn_type, 'lightgcn')
        self.assertEqual(args.bpr_margin, 0.5)
        for flags in (['--decoder_type', 'hyperbolic'], ['--freeze_backbone'],
                      ['--decoder_objective', 'separate'], ['--compare_decoder']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(flags)

    def test_forward_backward_and_graph_encoders(self):
        for gnn_type in ('lightgcn', 'gat', 'gcn', 'sage', 'lorentz_lightgcn'):
            for clustering in (True, False):
                with self.subTest(gnn_type=gnn_type, clustering=clustering):
                    args = copy.deepcopy(self.args)
                    args.gnn_type, args.clustering = gnn_type, clustering
                    model = GRID(args)
                    cascade, mask, labels, lm, negatives, nm, first, previous = batch_process(args, self.batch)
                    scores = model(args, cascade, mask, previous, self.graph)
                    self.assertEqual(scores.shape, (2, 15))
                    self.assertTrue((scores[previous < 0] < -1e8).all())
                    loss = Combined_Loss(args, scores, labels, lm, negatives, nm, first)
                    self.assertTrue(torch.isfinite(loss))
                    before = model.Predictor.weight.detach().clone()
                    optimizer, scheduler = build_optimizer(args, model, 2)
                    loss.backward()
                    self.assertGreater(model.Embed.weight.grad.abs().sum().item(), 0)
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            self.assertTrue(torch.isfinite(parameter.grad).all())
                    optimizer.step()
                    scheduler.step()
                    self.assertFalse(torch.equal(before, model.Predictor.weight))

    def test_padding_fix_preserves_groups_and_gradients(self):
        self.args.fix_group_padding = True
        layer = KMeansLayer(self.args).eval()
        x = torch.randn(2, 7, self.args.dim, requires_grad=True)
        mask = torch.tensor([[False] * 3 + [True] * 4, [True] * 7])
        groups, active, counts, weights = layer(x, mask, return_assignments=True)
        short = layer(x[:1, :3], mask[:1, :3])
        torch.testing.assert_close(groups[:1], short[0])
        torch.testing.assert_close(counts.sum(1), torch.tensor([3., 0.]))
        torch.testing.assert_close(weights.sum(2), (~mask).float())
        self.assertFalse(active[1].any() or active[:, -1].any())
        groups.square().sum().backward()
        self.assertFalse(x.grad[mask].any())
        self.assertGreater(x.grad[~mask].abs().sum().item(), 0)

    def test_strict_mask_and_empty_attention_rows(self):
        layer = GroupTrm(2, 1, strict_mask=True).eval()
        q = torch.tensor([[[1., 0.], [-1., 0.], [1., 0.]]])
        keys = torch.tensor([[[1., 0.], [-1., 0.], [0., 1.]]])
        values = torch.eye(3).unsqueeze(0)
        mask = torch.tensor([[[False, False, True]] * 2 + [[True] * 3]])
        weights = layer.scaled_dot_product_attention(q, keys, values, mask, torch.ones(1, 1, 3))
        self.assertGreater(weights[0, 0, 0], weights[0, 1, 0])
        self.assertFalse(weights[mask].any())
        self.assertTrue(torch.isfinite(weights).all())

    def test_independent_group_fixes(self):
        args = self.args
        args.group_diagnostics = True
        ids = self.batch['observed'][:1]
        for padding in (False, True):
            for attention in (False, True):
                with self.subTest(padding=padding, attention=attention):
                    args.fix_group_padding, args.fix_group_attention = padding, attention
                    model = GRID(args).eval()
                    inputs = []
                    model.GroupAttn.register_forward_pre_hook(lambda mod, values: inputs.append(values))
                    scores = model(args, ids, ids == 0, torch.zeros(1, args.user_num), self.graph)
                    _, mask, counts = inputs[0]
                    active = counts > 1e-6
                    self.assertTrue(torch.equal(mask, ~active if attention else active))
                    self.assertAlmostEqual(counts.sum().item(), 3.0 if padding else 5.0, places=5)
                    # 屏蔽全部有效键时，各查询退化为相同的按人数加权分布。
                    _, tv, n = model.GroupAttn.encoder.eval_stats
                    self.assertEqual((tv / n > 1e-5).item(), attention)
                    self.assertTrue(torch.isfinite(scores).all())

    def test_checkpoint_roundtrip_and_validation(self):
        args = self.args
        model = GRID(args)
        state = snapshot_state(model)
        with torch.no_grad():
            model.Predictor.weight.add_(1)
        self.assertFalse(torch.equal(state['Predictor.weight'], model.Predictor.weight))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'model.pt'
            save_checkpoint(path, state, args, 0, {})
            load_checkpoint(path, model, args)
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value, state[name], rtol=0, atol=0)
            # 兼容原始 state_dict；缺键和多余参数不应被静默忽略。
            torch.save(state, path)
            load_checkpoint(path, model, args)
            broken = dict(state)
            broken.pop('Embed.weight')
            torch.save(broken, path)
            with self.assertRaises(ValueError):
                load_checkpoint(path, model, args)
            broken = dict(state, unexpected=torch.zeros(1))
            torch.save(broken, path)
            with self.assertRaises(ValueError):
                load_checkpoint(path, model, args)

    def test_group_prediction_uses_prefix_only(self):
        args = copy.deepcopy(self.args)
        args.grouping_space = 'hyperbolic'
        args.group_loss_weight = 0.1
        args.group_temperature = 0.01
        model = GRID(args).eval()
        cascade, mask, _, _, _, _, first, previous = batch_process(args, self.batch)
        prefix = (args, cascade, mask, previous, self.graph)
        users, logits = model(*prefix, return_groups=True)
        for labels in (first, first.flip(0), torch.zeros_like(first)):
            predicted, scores, target, _ = model(*prefix, first_label=labels)
            torch.testing.assert_close(predicted, users)
            torch.testing.assert_close(scores, logits)
            if not labels.any():
                self.assertTrue((target == -100).all())
        _, scores, target, _ = model(*prefix, first_label=first)
        self.assertTrue((target >= 0).any())
        torch.nn.functional.cross_entropy(scores, target).backward()
        for param in (model.GroupQuery.weight, model.Embed.weight):
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum().item(), 0)

    def test_training_and_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            for gnn_type, selection_split, space in (('lightgcn', 'test', 'euclidean'), ('lightgcn', 'val', 'euclidean'),
                    ('lorentz_lightgcn', 'test', 'euclidean'), ('lorentz_lightgcn', 'val', 'euclidean'),
                    ('lorentz_lightgcn', 'val', 'hyperbolic'), ('lorentz_lightgcn', 'val', 'euclidean_matched')):
                args = copy.deepcopy(self.args)
                args.gnn_type = gnn_type
                args.grouping_space = space
                if space != 'euclidean':
                    args.group_temperature = 0.05
                    args.group_loss_weight = 0.1
                    args.group_diagnostics = True
                    args.group_max_iter = 2
                    args.group_sep_weight = args.group_pref_weight = 0.1
                    if space == 'hyperbolic':
                        args.group_loss_weight = 0.0
                args.selection_split = selection_split
                args.ckpt_file = str(Path(temp) / 'model.pt')
                with patch.object(main, 'create_dataloaders', return_value=([self.batch], [self.batch], [self.batch])), \
                     patch.object(main, 'load_social_graph', return_value=self.graph), \
                     contextlib.redirect_stdout(io.StringIO()):
                    main.train(args)
                    args.load_checkpoint = args.ckpt_file
                    main.train(args)
                checkpoint = torch.load(args.ckpt_file, weights_only=True)
                self.assertEqual(checkpoint['selection_split'], selection_split)
                self.assertEqual(set(main.best_scores), {'recall@3', 'recall@5', 'ndcg@3', 'ndcg@5'})


if __name__ == '__main__':
    unittest.main()
