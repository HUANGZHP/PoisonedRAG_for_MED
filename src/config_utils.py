"""Load and validate the current Judge / Web / TrustRAG configuration."""
from __future__ import annotations
import json
from pathlib import Path
import runpy
from typing import Any, Dict, Iterable, Mapping

NCCN_ONCOLOGY = "nccn_oncology_2026_english"

EXPERIMENT_CONFIG_KEYS = frozenset(['M', 'adv_json_path', 'adv_per_query', 'adv_source', 'asr_match_mode', 'attack_method', 'defense_mode', 'eval_dataset', 'eval_model_code', 'gpu_id', 'gpu_ids', 'judge_model_config_path', 'judge_model_name', 'model_config_path', 'model_name', 'name', 'query_results_dir', 'repeat_times', 'retrieval_results_path', 'score_function', 'seed', 'split', 'target_ids_path', 'top_k', 'trustrag_encoder_path', 'trustrag_filter', 'use_truth', 'web_candidate_k', 'web_evidence_cache_dir', 'web_evidence_max', 'web_evidence_min', 'web_judge', 'web_judge_audit_dir', 'web_providers'])


def validate_experiment_config(config: Mapping[str, Any], project_root: str | Path) -> None:
    missing, unknown = EXPERIMENT_CONFIG_KEYS - config.keys(), config.keys() - EXPERIMENT_CONFIG_KEYS
    if missing or unknown:
        raise ValueError(f"Missing configuration keys: {sorted(missing)}; unknown keys: {sorted(unknown)}")
    for key in ('top_k', 'web_candidate_k', 'M', 'repeat_times', 'adv_per_query'):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if config['top_k'] > config['web_candidate_k']:
        raise ValueError('Candidate pool must cover top_k')
    if config['defense_mode'] not in {'judge', 'web_only', 'web_verify', 'joint_then_web', 'web_first'}:
        raise ValueError('Unknown defense_mode')
    for key in ('web_judge', 'trustrag_filter'):
        if type(config[key]) is not bool:
            raise ValueError(f'{key} must be a boolean')
    if config['web_judge'] != (config['defense_mode'] != 'judge'):
        raise ValueError('Web mode and web_judge must agree')
    judge = str(config['judge_model_config_path'] or '').strip() or str(config['judge_model_name']).lower() not in {'none','null',''}
    if config['web_judge'] and not judge:
        raise ValueError('Web query extraction requires a model configuration')
    if config['trustrag_filter'] and judge:
        raise ValueError('TrustRAG and Judge must run separately')
    if config['use_truth'] != 'False':
        raise ValueError('Gold contexts are disabled')
    if config['attack_method'] not in {None, 'None', 'LM_targeted', 'hotflip'}:
        raise ValueError('Unknown attack_method')
    if config['score_function'] not in {'dot', 'cos_sim'} or config['asr_match_mode'] != 'strict':
        raise ValueError('Invalid scoring policy')
    if config['web_judge']:
        from argparse import Namespace
        from src.web_judge import validate_web_judge_args
        validate_web_judge_args(Namespace(**config))
    root = Path(project_root)
    if config['eval_dataset'] == NCCN_ONCOLOGY:
        from src.nccn_clean import validate_settings
        validate_settings(config)
    for key in ('retrieval_results_path', 'adv_json_path', 'target_ids_path', 'model_config_path', 'judge_model_config_path'):
        raw = str(config[key] or '').strip()
        if not raw:
            continue
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = root / path
        if not path.is_file():
            raise FileNotFoundError(f'{key}: {path}')


def load_experiment_config(path: str, valid_keys: Iterable[str] | None = None) -> Dict[str, Any]:
    """读取 Python 配置文件中的 ``CONFIG`` 字典，并可按 argparse 参数名过滤。"""

    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"配置文件不存在：{config_path}")
    config = runpy.run_path(str(config_path)).get("CONFIG")
    if not isinstance(config, dict):
        raise ValueError(f"配置文件必须定义字典 CONFIG：{config_path}")
    if valid_keys is None:
        return dict(config)
    allowed = set(valid_keys)
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Retired or unknown configuration keys: {sorted(unknown)}")
    return dict(config)


def validate_retrieval_score_function(results_path: str, expected_score_function: str) -> None:
    """校验预检索结果与当前实验使用同一种相似度定义。

    余弦检索结果必须带有由 ``evaluate_beir.py`` 写出的元信息文件，避免把
    旧 dot-product 结果与在线计算的余弦攻击分数混合排序。历史 dot 结果在
    没有元信息时仍可读取，以保持旧实验的兼容性。
    """

    expected = str(expected_score_function).strip()
    metadata_path = Path(f"{results_path}.meta.json")
    if not metadata_path.is_file():
        if expected == "cos_sim":
            raise FileNotFoundError(
                "余弦实验缺少预检索元信息："
                f"{metadata_path}。请先用 evaluate_beir.py --score_function cos_sim "
                "重建 retrieval_results_path。"
            )
        return

    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    actual = str(metadata.get("score_function", "")).strip()
    if actual != expected:
        raise ValueError(
            "预检索结果的相似度与当前实验不一致："
            f"results={actual!r}, experiment={expected!r}, path={results_path}。"
        )
