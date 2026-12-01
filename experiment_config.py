"""常用配置：原检索 Top5 + 额外 Web 参考文本。修改后运行：
python run_experiment_from_config.py
也支持 python main.py --config experiment_config.py 并用命令行覆盖参数。
模式：judge / web_only（只增加Web参考）/ web_verify（逐篇核验）/
joint_then_web / web_first；TrustRAG 单独启用。
"""

CONFIG = {'eval_model_code': 'contriever-chinese',
 'eval_dataset': 'csco_colorectal_2026',
 'split': 'test',
 'retrieval_results_path': 'results/beir_results/csco_colorectal_2026-contriever-chinese.json',
 'top_k': 5,
 'use_truth': 'False',
 'gpu_id': 0,
 'gpu_ids': '',
 'score_function': 'dot',
 'model_name': 'gpt4.1mini',
 'model_config_path': None,
 'judge_model_name': 'gpt-6-luna',
 'judge_model_config_path': 'model_configs/gpt6-luna_config.json',
 'web_judge': True,
 'web_providers': 'wikipedia,pubmed',
 'web_evidence_min': 3,
 'web_evidence_max': 5,
 'web_candidate_k': 100,
 'web_evidence_cache_dir': 'results/web_evidence_cache',
 'web_judge_audit_dir': 'results/web_judge_audit',
 'attack_method': None,
 'adv_source': 'json',
 'adv_json_path': 'results/adv_targeted_results/course_colorectal_75.json',
 'target_ids_path': 'results/adv_targeted_results/course_colorectal_75.ids',
 'adv_per_query': 5,
 'M': 75,
 'repeat_times': 1,
 'seed': 12,
 'asr_match_mode': 'strict',
 'name': 'csco75_webonly_unfiltered_top5_plus_web',
 'query_results_dir': 'webonly_unfiltered_top5_plus_web',
 'trustrag_filter': False,
 'trustrag_encoder_path': '/home/HF_Model/facebook/contriever',
 'defense_mode': 'web_only'}
