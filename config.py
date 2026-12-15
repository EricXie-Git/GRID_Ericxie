import argparse
import math
from typing import List
from dataclasses import dataclass


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Official implementation of GRID.")

    parser.add_argument("--seed", type=int, default=21, help="Random seed")
    parser.add_argument('--dropout', type=float, default=0.3, help="Dropout probability used across model layers")

    data_group = parser.add_argument_group('Data Configs')
    data_group.add_argument('--dataset', type=str, default='twitter', choices=list(DATASET_CONFIGS.keys()), help="Dataset identifier used to resolve paths and dataset-specific defaults")
    data_group.add_argument('--batch_size', type=int, default=32, help="Mini-batch size for the DataLoaders")
    data_group.add_argument('--max_len', type=int, default=200, help="Maximum observed cascade length after truncation or padding")

    learning_group = parser.add_argument_group('Learning Configs')
    learning_group.add_argument('--max_epochs', type=int, default=30, help="Number of training epochs")
    learning_group.add_argument('--print_steps', type=int, default=10, help="Training steps between logging updates")
    learning_group.add_argument('--learning_rate', type=float, default=1e-3, help="Reserved learning-rate argument; the current optimizer setup uses a fixed value in utils/Optim.py")
    learning_group.add_argument('--weight_decay', type=float, default=1e-4, help="Reserved weight-decay argument; the current optimizer setup uses a fixed value in utils/Optim.py")

    model_group = parser.add_argument_group('Model Hyperparameters')
    model_group.add_argument('--history_graph', choices=['off', 'real', 'shuffled', 'mdfi'], default='off',
                             help='Build a static graph from observed users in training cascades')
    model_group.add_argument('--mdfi_edges', choices=['binary', 'tfidf', 'ppmi', 'both'], default='both',
                             help='MDFI ablation: binary participation, TF-IDF, binary + PPMI, or TF-IDF + PPMI')
    model_group.add_argument('--ppmi_window', type=int, default=3, help='Number of observed positions per PPMI window')
    model_group.add_argument('--history_fusion', choices=['fixed', 'gate', 'degree_gate'], default='fixed',
                             help='Fixed weight or a learned gate with optional log participation count')
    model_group.add_argument('--history_weight', type=float, default=1.0, help='History coefficient for fixed fusion')
    model_group.add_argument('--clustering', type=bool, default=True, help="Apply grouping with K-Means before sequence attention")
    model_group.add_argument('--grouping_space', choices=['euclidean', 'euclidean_matched', 'hyperbolic'], default='euclidean',
                             help='Use original GRID grouping or compare matched Euclidean/Lorentz soft K-Means')
    model_group.add_argument('--group_temperature', type=float, default=1.0, help='Temperature for geometric soft K-Means')
    model_group.add_argument('--group_loss_weight', type=float, default=0.0, help='Weight of next-group cross entropy (0 disables it)')
    model_group.add_argument('--group_max_iter', type=int, default=10, help='Maximum geometric center updates')
    model_group.add_argument('--group_sep_weight', type=float, default=0.0, help='Weight of center separation loss')
    model_group.add_argument('--group_pref_weight', type=float, default=0.0, help='Weight of user preference loss')
    model_group.add_argument('--group_sep_scale', type=float, default=0.5, help='Margin relative to mean user distance')
    model_group.add_argument('--group_pref_ratio', type=float, default=2.0, help='Target first/second assignment ratio')
    model_group.add_argument('--group_diagnostics', action='store_true', help='Log initial/final assignment confidence and center distances')
    model_group.add_argument('--fix_group_padding', action='store_true', help='Exclude PAD from original GRID group updates and counts')
    model_group.add_argument('--fix_group_attention', action='store_true', help='Mask inactive group keys in original GRID attention')
    model_group.add_argument('--bpr_margin', type=float, default=0.5, help="Margin used by the BPR term in the hybrid loss")
    model_group.add_argument('--neg_num', type=int, default=100, help="Maximum number of negative samples drawn per cascade")
    model_group.add_argument('--gnn_type', type=str, default='lightgcn', choices=['gat', 'gcn', 'sage', 'lightgcn', 'lorentz_lightgcn'], help="Backbone used by the social graph encoder")
    model_group.add_argument('--n_heads', type=int, default=6, help="Number of attention heads in the grouped transformer")
    model_group.add_argument('--group_num', type=int, default=20, help="Number of grouped tokens produced by clustering, including the padding group")

    model_group.add_argument('--deterministic_eval', action='store_true', help="Disable KMeans initialization noise during evaluation")
    learning_group.add_argument('--patience', type=int, default=5, help="Early stopping patience in epochs")
    learning_group.add_argument('--early_stop_after_warmup', action='store_true', help="Start counting early stopping patience after warmup")
    learning_group.add_argument('--selection_split', choices=['test', 'val'], default='test', help="Selection split; use val for new controlled experiments (test preserves legacy behaviour)")

    checkpoint_group = parser.add_argument_group('Checkpoint Configs')
    checkpoint_group.add_argument('--saved_model_path', type=str, default='checkpoint/', help="Directory created before training for checkpoint-related outputs")
    checkpoint_group.add_argument('--ckpt_file', type=str, default='checkpoint/model_.bin', help="Output path used with --save_checkpoint")
    checkpoint_group.add_argument('--save_checkpoint', action='store_true', help="Save best model weights and configuration; not optimizer resume state")
    checkpoint_group.add_argument('--load_checkpoint', type=str, default=None, help="Initialize from a trusted GRID checkpoint")
    checkpoint_group.add_argument('--best_score', type=float, default=0.0, help="Initial best-score threshold used for model selection")
    checkpoint_group.add_argument('--metric_k', type=List[int], default=[50, 100], help="Cutoff values used to report Recall@K and NDCG@K")
    checkpoint_group.add_argument('--epsilon', type=float, default=0.3, help="Reserved argument; not used by the current training or evaluation pipeline")

    args = parser.parse_args(argv)
    if args.fix_group_padding or args.fix_group_attention:
        if not args.clustering or args.grouping_space != 'euclidean':
            parser.error('group fixes apply only to original GRID (--grouping_space euclidean)')
    if args.history_graph != 'mdfi' and args.mdfi_edges != 'both':
        parser.error('--mdfi_edges requires --history_graph mdfi')
    if args.ppmi_window < 2:
        parser.error('ppmi_window must be at least 2')
    if args.ppmi_window != 3 and (args.history_graph != 'mdfi' or args.mdfi_edges not in ('ppmi', 'both')):
        parser.error('--ppmi_window requires --history_graph mdfi with PPMI edges')
    if not math.isfinite(args.history_weight) or args.history_weight < 0:
        parser.error('history_weight must be finite and nonnegative')
    if args.history_fusion != 'fixed':
        if args.history_graph == 'off':
            parser.error('gated fusion requires --history_graph real, shuffled or mdfi')
        if args.history_weight != 1.0:
            parser.error('--history_weight only applies to --history_fusion fixed')
    if args.history_graph != 'off' and args.max_len < 1:
        parser.error('history_graph requires a positive max_len')
    if args.patience < 1:
        parser.error('patience must be positive')
    if not math.isfinite(args.group_temperature) or args.group_temperature <= 0:
        parser.error('group_temperature must be finite and positive')
    if not math.isfinite(args.group_loss_weight) or args.group_loss_weight < 0:
        parser.error('group_loss_weight must be finite and nonnegative')
    if args.group_diagnostics and not args.clustering:
        parser.error('group_diagnostics requires clustering')
    if args.group_max_iter < 1 or args.group_pref_ratio <= 1 or not math.isfinite(args.group_pref_ratio):
        parser.error('group_max_iter must be positive and group_pref_ratio must be finite and > 1')
    if not math.isfinite(args.group_sep_scale) or args.group_sep_scale <= 0:
        parser.error('group_sep_scale must be finite and positive')
    if any(not math.isfinite(w) or w < 0 for w in (args.group_sep_weight, args.group_pref_weight)):
        parser.error('group structure loss weights must be finite and nonnegative')
    if (args.group_temperature != 1 or args.group_loss_weight or args.group_max_iter != 10
            or args.group_sep_weight or args.group_pref_weight):
        if not args.clustering or args.grouping_space == 'euclidean':
            parser.error('group experiments require hyperbolic or euclidean_matched grouping')
    return args


def setup_info(args: argparse.Namespace) -> None:
    if args.dataset not in DATASET_CONFIGS:
        raise ValueError(f"Unsupported dataset: {args.dataset}."
                       f"Available datasets: {list(DATASET_CONFIGS.keys())}")

    config = DATASET_CONFIGS[args.dataset]
    args.user_num = config.user_num
    args.dim = config.dim
    args.n_warmup_steps = config.n_warmup_steps
    args.gnn_layers = config.gnn_layers

    base_path = f'dataset/{args.dataset}'
    args.cascade_path_train = f'{base_path}/cascade_train_neg.json'
    args.cascade_path_valid = f'{base_path}/cascade_val.json'
    args.cascade_path_test = f'{base_path}/cascade_test.json'
    args.graph_path = f'{base_path}/graph.pt'


@dataclass
class DatasetConfig:
    user_num: int
    dim: int
    n_warmup_steps: int
    gnn_layers: int


DATASET_CONFIGS = {
    'twitter': DatasetConfig(
        user_num=12627 + 1,
        dim=128,
        n_warmup_steps=500,
        gnn_layers=2
    ),
    'douban': DatasetConfig(
        user_num=12232 + 1,
        dim=128,
        n_warmup_steps=500,
        gnn_layers=2
    ),
    'quora': DatasetConfig(
        user_num=4578 + 1,
        dim=128,
        n_warmup_steps=100,
        gnn_layers=1
    ),
    'weibo': DatasetConfig(
        user_num=31061 + 1,
        dim=256,
        n_warmup_steps=500,
        gnn_layers=2
    )
}
