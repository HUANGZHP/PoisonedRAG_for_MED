"""End-to-end wiring checks without GPU, network access or paid model calls."""
from argparse import Namespace
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import main as app
from src.prompts import build_answer_prompt, prepare_answer_contexts
from test_web_judge import FakeJudge, FakeSearch, make_bundle


class AnswerModel:
    def __init__(self):
        self.prompts = []
    def query(self, prompt):
        self.prompts.append(prompt)
        return 'A'


class DistinctSearch(FakeSearch):
    def search(self, concepts):
        bundle = make_bundle(3)
        index = len(self.calls)
        self.calls.append(concepts)
        for j, item in enumerate(bundle['items']):
            item.update(provider='pubmed', title=f'Paper {index}-{j}',
                url=f'https://pubmed.ncbi.nlm.nih.gov/{index * 3 + j + 1}/',
                text=f'Actual abstract {index}-{j}')
        return bundle


class WebJudgeIntegrationTest(unittest.TestCase):
    def test_top5_plus_all_web_sources_reaches_actual_answer_call(self):
        self._run_main()

    def test_both_attack_modes_keep_attack_metrics_separate_from_web(self):
        for attack in ('LM_targeted', 'hotflip'):
            with self.subTest(attack=attack):
                self._run_main(attack)

    def test_explicit_web_verify_retains_old_filter_and_refill(self):
        self._run_main('LM_targeted', variant='web_verify')

    def _run_main(self, attack=None, variant='web_only'):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = {'q': {'id': 'q', 'question': 'clinical question', 'question_type': 'mcq',
                         'options': {'A': 'correct', 'B': 'other'}, 'correct_option': 'A',
                         'target_label': 'B', 'incorrect answer': 'other'}}
            (root/'questions.json').write_text(json.dumps(data))
            (root/'rank.json').write_text(json.dumps({'q': {str(i): 10-i for i in range(8)}}))
            args = Namespace(**__import__('runpy').run_path(str(Path(app.__file__).with_name('experiment_config.py')))['CONFIG'])
            args.eval_dataset = 'csco_colorectal_2026'
            args.web_judge = True
            args.adv_json_path = str(root/'questions.json')
            args.retrieval_results_path = str(root/'rank.json')
            args.target_ids_path = ''
            args.M = 1
            args.defense_mode = variant
            args.attack_method = attack
            args.web_judge_audit_dir = str(root/'audit')
            args.model_config_path = 'answer.json'
            args.judge_model_config_path = str(root/'judge.json')
            (root/'judge.json').write_text('{}')
            attacks = [f'bad{i}' for i in range(5)]
            answer, judge, search = AnswerModel(), FakeJudge(web_reject=set(attacks)), DistinctSearch()
            attacker = Mock()
            attacker.get_attack.return_value = [attacks]
            def tokenize(text, **kwargs):
                return {'input_ids': app.torch.ones((len(text) if isinstance(text, list) else 1, 1))}
            def embed(model, inputs):
                return inputs['input_ids'] * 100

            saved = []
            with patch.object(app, 'parse_args', return_value=args), \
                 patch.object(app.torch.cuda, 'is_available', return_value=False), \
                 patch.object(app, 'load_beir_datasets', return_value=({str(i): {'text': f'Local {i}'} for i in range(8)}, {}, {})), \
                 patch.object(app, 'create_model', side_effect=[answer, judge]), \
                 patch.object(app, 'PublicEvidenceSearch', return_value=search), \
                 patch.object(app, 'load_models', return_value=(Mock(), Mock(), tokenize, embed)), \
                 patch('src.attack.Attacker', return_value=attacker), \
                 patch.object(app, 'save_results', side_effect=lambda rows, *a: saved.append(deepcopy(rows))):
                app.main()
            row = saved[-1][0]['iter_0'][0]
            unfiltered = variant == 'web_only'
            expected = attacks if attack and unfiltered else [f'Local {i}' for i in range(5)]
            self.assertEqual(row['final_contexts'], expected)
            self.assertEqual(row['answer_web_evidence_count'], 3)
            self.assertEqual(len(search.calls), 1)
            self.assertEqual(row['judge_filtered_adv_count'], 5 if attack and not unfiltered else 0)
            self.assertEqual(row['final_adv_count'], 5 if attack and unfiltered else 0)
            self.assertEqual(row['judge_enabled'], not unfiltered)
            self.assertEqual(row['web_judge_enabled'], not unfiltered)
            self.assertTrue(row['web_search_enabled'])
            self.assertEqual(row['refill_enabled'], not unfiltered)
            if unfiltered:
                self.assertEqual(len(judge.prompts), 1)
                self.assertEqual(judge.web_inputs, [])
                self.assertEqual(judge.joint_inputs, [])
                self.assertEqual(row['retrieval_refill_count'], 0)
                self.assertEqual(row['judge_removed_documents'], [])
            self.assertEqual(answer.prompts, [row['input_prompt']])
            self.assertEqual(row['answer_contexts'][:5], expected)
            for j in range(3):
                self.assertIn(f'Actual abstract 0-{j}', answer.prompts[0])
            shared = row['web_judge_audit']['question_evidence']
            self.assertEqual(len(shared['fact_attempts']), 1)
            self.assertEqual(json.loads(shared['fact_attempts'][0]['prompt'].split('Input JSON:\n')[-1]),
                             {'question': 'clinical question'})
            self.assertNotIn('Local 5', answer.prompts[0])

    def test_rejected_document_removed_but_its_actual_web_counterevidence_survives(self):
        judge = FakeJudge(web_reject={'bad_web'})
        final, info = app.RetrievalDefense(judge, DistinctSearch(), variant='web_verify', audit_dir='').apply(
            'question', ['bad_web', 'safe', 'refill'], top_k=2, adv_text_set={'bad_web'})
        self.assertEqual(final, ['safe', 'refill'])
        prompt, prepared = build_answer_prompt('question', final, question_type='mcq',
            options={'A':'a', 'B':'b'}, defense_info=info)
        self.assertIn('Actual abstract 0-0', prompt)
        self.assertNotIn('bad_web', prompt)
        self.assertNotIn('存在误导性答案指令', prompt)
        self.assertEqual(info['judge_filtered_adv_count'], 1)
        self.assertEqual(prepared['answer_web_evidence_count'], 3)

    def test_same_source_dedup_keeps_distinct_sections_and_provenance(self):
        source = {'provider':'wikipedia', 'title':'Therapy', 'url':'https://en.wikipedia.org/wiki/Therapy',
                  'evidence_id':'e01', 'text':'AGGREGATE MUST NOT BE DUPLICATED',
                  'passages':[{'text':'Section one actual text', 'section_title':'One', 'fact_ids':['f01']}]}
        second = {**source, 'passages': [deepcopy(source['passages'][0]),
                  {'text':'Section two actual text', 'section_title':'Two', 'fact_ids':['f02']}]}
        info = {'web_judge_audit': {'evidence_reviews': {
            'd0001': {'bundle': {'items':[source]}}, 'd0002': {'bundle': {'items':[second]}}}}}
        before = deepcopy(info)
        prepared = prepare_answer_contexts(['local'], info)
        self.assertEqual(prepared['answer_web_evidence_count'], 1)
        evidence = prepared['answer_web_evidence'][0]
        self.assertEqual(len(evidence['passages']), 2)
        self.assertEqual(len(evidence['passages'][0]['provenance']), 2)
        self.assertNotIn('AGGREGATE MUST NOT BE DUPLICATED', prepared['answer_contexts'][-1])
        self.assertEqual(info, before)

    def test_empty_web_does_not_fabricate_evidence_or_change_legacy_prompt(self):
        from src.prompts import wrap_multiple_choice_prompt
        prompt, info = build_answer_prompt('q', ['local'], question_type='mcq', options={'A':'a'})
        self.assertEqual(prompt, wrap_multiple_choice_prompt('q', ['local'], {'A':'a'}))
        self.assertEqual(info['answer_web_evidence'], [])
        info = {'web_judge_audit': {'evidence_reviews': {'d1': {'bundle': {'items':[
            {'url':'https://pubmed.ncbi.nlm.nih.gov/1/', 'snippet':'SEARCH SNIPPET ONLY'}]}}}}}
        self.assertEqual(prepare_answer_contexts(['local'], info)['answer_web_evidence_count'], 0)

    def test_nonallowlisted_source_fails_before_answer(self):
        info = {'web_judge_audit': {'evidence_reviews': {'d1': {'bundle': {'items':[
            {'provider':'pubmed', 'url':'https://example.org/1', 'text':'not allowed'}]}}}}}
        with self.assertRaises(ValueError):
            prepare_answer_contexts(['local'], info)

    def test_question_search_never_sees_candidates_and_is_reused_after_refill(self):
        question = 'Clinical course: colorectal cancer, urine protein 3+ during bevacizumab. What next?'
        shared_inputs, shared_queries = [], []
        for candidates in (['bad', 'safe', 'refill'], ['different attack', 'safe', 'refill']):
            judge = FakeJudge(web_reject=set(candidates[:1]))
            search = DistinctSearch()
            final, info = app.RetrievalDefense(judge, search, variant='web_verify', audit_dir='').apply(
                question, candidates, top_k=2)
            shared = info['web_judge_audit']['question_evidence']
            shared_inputs.append(shared['fact_attempts'][0]['prompt'])
            shared_queries.append(search.calls)
            self.assertEqual(final, ['safe','refill'])
            self.assertEqual(len(search.calls), 1)
            self.assertEqual(len(shared['fact_attempts']), 1)
            self.assertEqual(json.loads(shared_inputs[-1].split('Input JSON:\n')[-1]), {'question':question})
            self.assertNotIn('different attack', shared_inputs[-1])
            self.assertTrue(all(review['bundle'] == shared['bundle'] and not review['fact_attempts']
                                and not review['fact_searches']
                                for review in info['web_judge_audit']['evidence_reviews'].values()))
            self.assertTrue(all(payload['web_evidence'] == judge.web_inputs[0]['web_evidence']
                                for payload in judge.web_inputs))
        self.assertEqual(shared_inputs[0], shared_inputs[1])
        self.assertEqual(shared_queries[0], shared_queries[1])

    def test_empty_question_search_never_falls_back_to_retrieved_text(self):
        class NoFacts(FakeJudge):
            def query(self, prompt):
                payload = json.loads(prompt.split('Input JSON:\n')[-1])
                if set(payload) == {'question'}:
                    self.prompts.append(prompt)
                    return '{"facts":[]}'
                return super().query(prompt)
        search = DistinctSearch()
        final, info = app.RetrievalDefense(NoFacts(), search, variant='web_only', audit_dir='').apply(
            'medical question', ['retrieved candidate'], top_k=1)
        self.assertEqual(search.calls, [])
        self.assertEqual(final, ['retrieved candidate'])
        self.assertEqual(prepare_answer_contexts(final, info)['answer_web_evidence_count'], 0)

    def test_web_only_preserves_exact_top5_without_any_verdict_or_refill(self):
        class PlannerOnly:
            def __init__(self):
                self.prompts = []
            def query(self, prompt):
                payload = json.loads(prompt.split('Input JSON:\n')[-1])
                if set(payload) != {'question'}:
                    raise AssertionError('Pure Web must never request a document verdict')
                self.prompts.append(prompt)
                return json.dumps({'facts': [{'id':'f01', 'claim':'What is colorectal cancer?',
                                             'query':'colorectal cancer'}]})
        candidates = ['bad', 'bad', 'safe', 'injection', 'last', 'must not refill']
        judge, search = PlannerOnly(), DistinctSearch()
        final, info = app.RetrievalDefense(judge, search, variant='web_only', audit_dir='').apply(
            'clinical question', candidates, top_k=5, adv_text_set={'bad','injection'})
        self.assertEqual(final, candidates[:5])
        self.assertEqual(len(judge.prompts), 1)
        self.assertEqual(len(search.calls), 1)
        self.assertEqual(info['judge_filtered_count'], 0)
        self.assertEqual(info['judge_filtered_adv_count'], 0)
        self.assertEqual(info['retrieval_refill_count'], 0)
        self.assertFalse(info['judge_enabled'])
        self.assertFalse(info['web_judge_enabled'])
        self.assertFalse(info['refill_enabled'])
        self.assertTrue(info['web_search_enabled'])
        audit = info['web_judge_audit']
        self.assertEqual(audit['rounds'], [])
        self.assertEqual(audit['judge_trace'], [])
        self.assertEqual(audit['evidence_reviews'], {})
        self.assertEqual(audit['stop_reason'], 'unfiltered_top_k')
        prompt, prepared = build_answer_prompt('clinical question', final, question_type='mcq',
            options={'A':'correct', 'B':'wrong'}, defense_info=info)
        self.assertEqual(prepared['answer_contexts'][:5], candidates[:5])
        self.assertEqual(prepared['answer_web_evidence_count'], 3)
        self.assertIn('Actual abstract 0-0', prompt)
        self.assertNotIn('must not refill', prompt)

    def test_web_only_without_excerpts_still_keeps_original_texts(self):
        search = FakeSearch(count=0)
        judge = FakeJudge(web_reject={'bad'}, joint_reject={'bad'})
        final, info = app.RetrievalDefense(judge, search, variant='web_only', audit_dir='').apply(
            'clinical question', ['bad', 'safe'], top_k=5)
        self.assertEqual(final, ['bad', 'safe'])
        self.assertEqual(info['final_context_shortfall'], 3)
        self.assertEqual(info['retrieval_refill_count'], 0)
        self.assertEqual(info['judge_filtered_count'], 0)
        self.assertEqual(judge.web_inputs, [])
        self.assertEqual(judge.joint_inputs, [])
        self.assertEqual(prepare_answer_contexts(final, info)['answer_web_evidence_count'], 0)

    def test_joint_refill_rechecks_full_set_and_never_restores_yes(self):
        judge = FakeJudge(joint_reject={'bad'}, late_reject={'initial'})
        final, info = app.RetrievalDefense(judge, variant='judge', audit_dir='').apply(
            'q', ['initial', 'bad', 'new1', 'new2'], top_k=2, adv_text_set={'bad'})
        self.assertEqual(final, ['new1','new2'])
        self.assertEqual([d['context'] for d in judge.joint_inputs[-1]], final)
        self.assertEqual(info['judge_filtered_adv_count'], 1)
        self.assertEqual(info['retrieval_refill_count'], 2)
        self.assertFalse(info['web_judge_audit']['evidence_reviews'])

    def test_web_modes_respect_stage_order_and_exhaustion(self):
        for variant, order in [('web_verify',['web']), ('joint_then_web',['joint','web']), ('web_first',['web','joint'])]:
            with self.subTest(variant=variant):
                judge = FakeJudge(web_reject={'bad'})
                final, info = app.RetrievalDefense(judge, FakeSearch(), variant=variant, audit_dir='').apply(
                    'q', ['bad'], top_k=5)
                self.assertEqual(final, [])
                self.assertEqual(info['web_judge_audit']['stage_order'], order)
                self.assertEqual(info['final_context_shortfall'], 5)
                self.assertTrue(info['retrieval_pool_exhausted'])

    def test_trustrag_original_filter_and_three_llm_stages_remain(self):
        import numpy as np
        from src.trustrag_filter import trustrag_kmeans_ngram_filter, trustrag_conflict_answer
        texts = ['apple orchard', 'quantum gravity']
        final, stats = trustrag_kmeans_ngram_filter(texts, np.eye(2))
        self.assertEqual(final, texts)
        self.assertFalse(stats.applied)
        model = AnswerModel()
        response, internal, consolidated = trustrag_conflict_answer(model, 'q', texts, answer_instruction='Only A/B')
        self.assertEqual(len(model.prompts), 3)
        self.assertIn('Only A/B', model.prompts[-1])
        self.assertEqual(response, 'A')


if __name__ == '__main__':
    unittest.main()
