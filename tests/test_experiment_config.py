import ast
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

from src.config_utils import EXPERIMENT_CONFIG_KEYS, validate_experiment_config

ROOT = Path(__file__).resolve().parents[1]


class ExperimentConfigTest(unittest.TestCase):
    def setUp(self):
        self.baseline = runpy.run_path(str(ROOT/'experiment_config.py'))['CONFIG']
        self.config = {**self.baseline, 'eval_dataset':'csco_colorectal_2026', 'defense_mode':'web_only',
                       'web_judge':True, 'judge_model_name':'gpt-6-luna'}

    def validate(self, config):
        with patch.object(Path, 'is_file', return_value=True):
            validate_experiment_config(config, ROOT)

    def test_config_matches_single_main_cli(self):
        tree = ast.parse((ROOT/'main.py').read_text())
        keys = {arg.value[2:] for node in ast.walk(tree) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument'
                for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                and arg.value.startswith('--')} - {'config'}
        self.assertEqual(keys, set(self.config))
        self.assertEqual(keys, EXPERIMENT_CONFIG_KEYS)
        self.assertEqual(self.baseline['top_k'], 5)
        self.assertEqual(self.baseline['M'], 1134)
        self.assertEqual(self.baseline['eval_dataset'], 'nccn_oncology_2026_english')
        self.assertIsNone(self.baseline['attack_method'])
        self.assertFalse(self.baseline['web_judge'])
        self.validate(self.baseline)

    def test_all_retained_defenses_and_no_defense_are_valid(self):
        for mode in ('judge','web_only','web_verify','joint_then_web','web_first'):
            self.validate({**self.config, 'defense_mode':mode, 'web_judge':mode != 'judge'})
        self.validate({**self.config, 'defense_mode':'judge', 'web_judge':False,
                       'trustrag_filter':True, 'judge_model_name':'None', 'judge_model_config_path':''})
        self.validate({**self.config, 'defense_mode':'judge', 'web_judge':False,
                       'judge_model_name':'None', 'judge_model_config_path':''})

    def test_nccn_requires_clean_baseline_settings(self):
        for changes in ({'attack_method':'LM_targeted'}, {'attack_method':'hotflip'},
                        {'adv_json_path':'unexpected.json'}, {'judge_model_name':'gpt-6-luna'},
                        {'top_k':10}, {'repeat_times':2}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.validate({**self.baseline, **changes})

    def test_invalid_or_retired_config_fails_before_models_load(self):
        for changes in ({'topk':5}, {'gag_enabled':True}, {'top_k':0}, {'top_k':101},
                        {'web_judge':False}, {'trustrag_filter':True},
                        {'judge_model_name':'None','judge_model_config_path':''},
                        {'use_truth':'True'}, {'web_providers':'evil'}, {'web_evidence_max':6}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.validate({**self.config, **changes})


if __name__ == '__main__':
    unittest.main()
