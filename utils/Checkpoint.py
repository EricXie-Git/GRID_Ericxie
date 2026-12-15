"""通用模型检查点：保存最佳权重并校验加载配置，不恢复优化器状态。"""

import logging
from pathlib import Path

import torch


MODEL_CONFIG_KEYS = ('dataset', 'dim', 'user_num', 'gnn_type', 'gnn_layers',
                     'clustering', 'grouping_space', 'group_num', 'n_heads', 'max_len', 'dropout',
                     'deterministic_eval', 'group_temperature', 'group_loss_weight', 'group_max_iter',
                     'group_sep_weight', 'group_pref_weight', 'group_sep_scale', 'group_pref_ratio',
                     'fix_group_padding', 'fix_group_attention', 'history_graph', 'history_fusion',
                     'history_weight', 'mdfi_edges', 'ppmi_window', 'seed')


def snapshot_state(model):
    # 复制实际张量，避免最佳权重随后续训练一起变化。
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def save_checkpoint(path, state, args, epoch, scores):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state': state,
                'model_config': {k: getattr(args, k) for k in MODEL_CONFIG_KEYS if hasattr(args, k)},
                'epoch': epoch, 'selection_split': getattr(args, 'selection_split', 'test'),
                'selection_scores': scores}, path)


def load_checkpoint(path, model, args):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    state = checkpoint.get('model_state', checkpoint)
    config = checkpoint.get('model_config', {})
    if config:
        # 旧版几何分组检查点固定温度为 1，未包含群监督头。
        config = {'fix_group_padding': False, 'fix_group_attention': False,
                  'history_graph': 'off', 'history_fusion': 'fixed', 'group_temperature': 1.0,
                  'group_loss_weight': 0.0, 'group_max_iter': 10, **config}
    mode = config.get('history_graph', 'off')
    if mode != 'off' and 'history_blocks' in config:
        # 旧版仅保存了权重，时间分段图与当前的静态图语义不同。
        logging.warning('Temporal history checkpoint: reusing weights with the static observed graph. '
                        'Predictions may differ from the original run.')
    for key in MODEL_CONFIG_KEYS:
        if mode == 'off' and key in ('history_weight', 'history_fusion'):
            continue
        if key in ('mdfi_edges', 'ppmi_window') and mode != 'mdfi':
            continue
        if key == 'ppmi_window' and config.get('mdfi_edges') not in ('ppmi', 'both'):
            continue
        if mode != 'shuffled' and key == 'seed':
            continue
        if key not in config or not hasattr(args, key) or key in ('dropout', 'deterministic_eval'):
            continue
        if config[key] != getattr(args, key):
            raise ValueError(f'Checkpoint configuration mismatch: {key}={config[key]}, requested {getattr(args, key)}')
    expected = model.state_dict()
    missing = set(expected) - set(state)
    unexpected = set(state) - set(expected)
    if unexpected or missing:
        raise ValueError(f'Checkpoint keys mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}')
    for name, value in state.items():
        if value.shape != expected[name].shape:
            raise ValueError(f'Checkpoint shape mismatch: {name}')
    model.load_state_dict(state)
    logging.info('Loaded checkpoint %s', path)
    if not config:
        logging.warning('Legacy state_dict: tensor shapes checked; configuration metadata unavailable')
