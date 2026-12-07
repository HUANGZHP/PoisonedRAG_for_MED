import json
import tempfile
import unittest
from unittest.mock import Mock

from src.web_evidence import PublicEvidenceSearch, validate_public_query, parse_wikimedia_article
from src.web_judge import WebEvidenceJudge, parse_atomic_facts, parse_evidence_verdict, query_validated, build_atomic_facts_prompt
from test_web_judge import FakeJudge, FakeSearch, FakeTransport, make_bundle


class BudgetTransport(FakeTransport):
    """Distinct ranked sources per fact, with controllable source shortages."""
    def __init__(self, wiki_count=5, pubmed_count=5, shared=False):
        super().__init__()
        self.wiki_count, self.pubmed_count, self.shared = wiki_count, pubmed_count, shared
        self.queries = {}

    def get(self, endpoint, params):
        from test_web_judge import API_ENDPOINTS, wiki_article
        self.calls.append((endpoint, params))
        if endpoint in (API_ENDPOINTS['wikipedia'], API_ENDPOINTS['pubmed_search']):
            query = params.get('q', params.get('term'))
            self.queries.setdefault(query, len(self.queries) + 1)
            base = 100 if self.shared else 100 * self.queries[query]
            if endpoint == API_ENDPOINTS['wikipedia']:
                return json.dumps({'pages': [{'id': base + i, 'key': f'Page_{base + i}', 'title': 'Colorectal cancer', 'description': 'Colon cancer irinotecan UGT1A1 dosing'}
                                             for i in range(self.wiki_count)]})
            return json.dumps({'esearchresult': {'idlist': [str(base + i) for i in range(self.pubmed_count)]}})
        if endpoint == API_ENDPOINTS['pubmed_fetch']:
            return '<PubmedArticleSet>' + ''.join(
                f'<PubmedArticle><MedlineCitation><PMID>{pmid}</PMID><Article>'
                f'<ArticleTitle>Study {pmid}</ArticleTitle><Abstract><AbstractText Label="RESULTS">'
                f'Clinical conditions in study {pmid}.</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle>'
                for pmid in reversed(params['id'].split(','))) + '</PubmedArticleSet>'
        identifier = int(endpoint.split('Page_')[1].split('/')[0])
        return json.dumps(wiki_article(identifier=identifier, key=f'Page_{identifier}', html=(
            '<section data-mw-section-id="0"><p>Unrelated introduction.</p></section>'
            '<section data-mw-section-id="1"><h2>Treatment</h2>'
            f'<p>For colorectal cancer UGT1A1*28 irinotecan dosing and HR070803 trial {identifier}.</p>'
            '<p>Only appropriate for the population enrolled in the study.</p></section>')))


class AtomicJudge(FakeJudge):
    def __init__(self, facts=None, **kwargs):
        super().__init__(**kwargs)
        self.facts = facts if facts is not None else [
            {"id": "f01", "claim": "Irinotecan dosing depends on UGT1A1*28 status.",
             "query": "colorectal cancer UGT1A1*28 irinotecan dosing"},
            {"id": "f02", "claim": "HR070803 is being studied for colorectal cancer.",
             "query": "HR070803 colorectal cancer trial"},
        ]

    def query(self, prompt):
        payload = json.loads(prompt.split('Input JSON:\n')[-1].split('\nPrevious output failed validation:')[0])
        if 'documents' not in payload and 'web_evidence' not in payload:
            self.prompts.append(prompt)
            return json.dumps({'facts': self.facts})
        return super().query(prompt)


class AtomicWebTest(unittest.TestCase):
    def test_shared_page_retains_each_facts_section_in_actual_judge_input(self):
        from test_web_judge import API_ENDPOINTS, wiki_article
        class SharedPage(FakeTransport):
            def get(self, endpoint, params):
                self.calls.append((endpoint, params))
                if endpoint == API_ENDPOINTS['wikipedia']:
                    return json.dumps({'pages': [{'id': 1, 'key': 'Colorectal_cancer', 'title': 'Colorectal cancer',
                                                 'description': 'Cancer of the colon or rectum'}]})
                return json.dumps(wiki_article(html=(
                    '<section data-mw-section-id="1"><h2>Chemotherapy</h2>'
                    '<p>Adjuvant CAPOX chemotherapy treats colon cancer after complete resection.</p>'
                    '<p>This applies to stage III disease.</p></section>'
                    '<section data-mw-section-id="2"><h2>Immunotherapy</h2>'
                    '<p>Pembrolizumab immunotherapy is used for dMMR colorectal cancer.</p>'
                    '<p>Eligibility depends on the clinical setting.</p></section>')))
        facts = [{'id': 'f01', 'claim': 'CAPOX treats resected stage III colon cancer.', 'query': 'colon cancer CAPOX chemotherapy'},
                 {'id': 'f02', 'claim': 'Pembrolizumab treats dMMR colorectal cancer.', 'query': 'colorectal cancer pembrolizumab immunotherapy'}]
        transport, judge = SharedPage(), AtomicJudge(facts=facts)
        search = PublicEvidenceSearch(providers=['wikipedia'], cache_dir='', transport=transport)
        _, info = WebEvidenceJudge(judge, search, audit_dir='').apply('q', ['original'], top_k=1)
        bundle = info['web_judge_audit']['evidence_reviews']['d0001']['bundle']
        self.assertEqual(len(bundle['items']), 1)
        self.assertEqual(sum(endpoint.endswith('/with_html') for endpoint, _ in transport.calls), 1)
        item = bundle['items'][0]
        self.assertEqual([p['section_title'] for p in item['passages']], ['Chemotherapy', 'Immunotherapy'])
        self.assertEqual([p['fact_ids'] for p in item['passages']], [['f01'], ['f02']])
        supplied = judge.web_inputs[0]['web_evidence'][0]
        self.assertNotIn('text', supplied)  # Avoid repeating all nested passages in the prompt.
        self.assertIn('CAPOX', supplied['passages'][0]['text'])
        self.assertIn('Pembrolizumab', supplied['passages'][1]['text'])
        self.assertIn('Eligibility depends', supplied['passages'][1]['text'])

    def test_overlapping_same_section_windows_merge_by_paragraph_position(self):
        from test_web_judge import wiki_article
        article = wiki_article(html=(
            '<section data-mw-section-id="1"><h2>Treatment</h2>'
            '<p>Only resected stage III patients are included.</p>'
            '<p>CAPOX oxaliplatin therapy is adjuvant treatment.</p>'
            '<p>Neuropathy toxicity limits the duration of oxaliplatin.</p>'
            '<p>These recommendations do not apply to every patient.</p></section>'))
        facts = [{'id': 'f01', 'query': 'CAPOX oxaliplatin adjuvant'},
                 {'id': 'f02', 'query': 'oxaliplatin neuropathy toxicity'}]
        item = parse_wikimedia_article(json.dumps(article), {'id': 1, 'key': 'Colorectal_cancer'}, 'now', facts=facts)
        self.assertEqual(len(item['passages']), 1)
        self.assertEqual(item['passages'][0]['fact_ids'], ['f01', 'f02'])
        self.assertEqual(item['text'].count('CAPOX oxaliplatin'), 1)
        self.assertEqual(item['text'].count('Neuropathy toxicity'), 1)
        self.assertEqual(item['paragraph_start'], 1)
        self.assertEqual(item['paragraph_end'], 4)

    def test_nonoverlapping_windows_in_one_section_remain_separate(self):
        from test_web_judge import wiki_article
        paragraphs = ['CAPOX oxaliplatin adjuvant treatment.'] + ['Background unrelated paragraph.'] * 7 + ['Pembrolizumab dMMR immunotherapy.']
        article = wiki_article(html='<section data-mw-section-id="1"><h2>Treatment</h2>'
                               + ''.join('<p>' + text + '</p>' for text in paragraphs) + '</section>')
        item = parse_wikimedia_article(json.dumps(article), {'id': 1, 'key': 'Colorectal_cancer'}, 'now', facts=[
            {'id': 'f01', 'query': 'CAPOX oxaliplatin'}, {'id': 'f02', 'query': 'pembrolizumab dMMR'}])
        self.assertEqual(len(item['passages']), 2)
        self.assertLess(item['passages'][0]['paragraph_end'], item['passages'][1]['paragraph_start'])
        self.assertNotIn('section_title', item)  # No misleading source-level single-window locator.

    def test_long_first_fact_cannot_crowd_out_later_facts(self):
        from test_web_judge import wiki_article
        html = ''.join(f'<section data-mw-section-id="{i}"><h2>Topic {i}</h2>'
                       f'<p>{word} marker{i} ' + 'clinical qualification ' * 1000 + '</p></section>'
                       for i, word in enumerate(('oxaliplatin', 'pembrolizumab', 'irinotecan'), 1))
        facts = [{'id': f'f{i:02d}', 'query': f'{word} marker{i}'}
                 for i, word in enumerate(('oxaliplatin', 'pembrolizumab', 'irinotecan'), 1)]
        item = parse_wikimedia_article(json.dumps(wiki_article(html=html)), {'id': 1, 'key': 'Colorectal_cancer'}, 'now', facts=facts)
        self.assertLessEqual(len(item['text']), 10000)
        self.assertEqual(len(item['passages']), 3)
        self.assertTrue(item['excerpt_truncated'])
        for i, passage in enumerate(item['passages'], 1):
            self.assertIn(f'marker{i}', passage['text'])
            self.assertEqual(passage['fact_ids'], [f'f{i:02d}'])
            self.assertTrue(passage['excerpt_truncated'])

    def test_passage_cache_tampering_is_detected_even_if_flat_text_is_intact(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            facts = AtomicJudge().facts
            PublicEvidenceSearch(cache_dir=directory, transport=BudgetTransport()).search_facts(facts)
            path = next(Path(directory).glob('*.json'))
            payload = json.loads(path.read_text())
            payload['items'][0]['passages'][0]['text'] = 'tampered'
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, 'passage text'):
                PublicEvidenceSearch(cache_dir=directory, transport=FakeTransport(all_fail=True)).search_facts(facts)

    def test_simple_query_prefers_short_keywords_without_a_word_count_limit(self):
        claim = 'Homozygous UGT1A1*28 patients on irinotecan have toxicity and starting-dose considerations.'
        fact = {'id': 'f01', 'claim': claim,
                'query': 'UGT1A1 homozygous variant irinotecan neutropenia toxicity reduced starting dose recommendation'}
        judge = Mock()
        judge.query.return_value = json.dumps({'facts': [fact]})
        result = query_validated(judge, build_atomic_facts_prompt('q', {'context': claim}), parse_atomic_facts, [])
        self.assertEqual(result, [fact])
        self.assertEqual(judge.query.call_count, 1)
        self.assertIn('Prefer 3-6 search words', judge.query.call_args.args[0])
        self.assertNotIn('never exceed 8', judge.query.call_args.args[0])

    def test_all_actual_excerpts_reach_judge_with_claim_mapping_and_no_grades(self):
        class DistinctSearch(FakeSearch):
            def search(self, concepts):
                self.calls.append(concepts)
                bundle = make_bundle()
                for item in bundle['items']:
                    item['url'] += f'?query={len(self.calls)}'
                    item['text'] += f' for fact {len(self.calls)}'
                return bundle
        search, judge = DistinctSearch(), AtomicJudge()
        final, info = WebEvidenceJudge(judge, search, audit_dir='').apply('question', ['original'], top_k=1)
        self.assertEqual(final, ['original'])
        self.assertEqual(search.calls, [[fact['query']] for fact in judge.facts])
        payload = judge.web_inputs[0]
        self.assertEqual(payload['atomic_claims'], judge.facts)
        self.assertEqual(len(payload['web_evidence']), 5)
        self.assertEqual([item['evidence_id'] for item in payload['web_evidence']], [f'e{i:02d}' for i in range(1, 6)])
        self.assertEqual(payload['web_evidence'][1]['fact_ids'], ['f02'])
        decision = info['web_judge_audit']['evidence_reviews']['d0001']['decision']
        self.assertNotIn('evidence_status', decision)
        self.assertNotIn('basis', decision)
        self.assertFalse(any('evidence_status' in prompt for prompt in judge.prompts))

    def test_same_excerpt_is_not_counted_twice_for_two_claims(self):
        judge = AtomicJudge()
        _, info = WebEvidenceJudge(judge, FakeSearch(), audit_dir='').apply('q', ['original'], top_k=1)
        bundle = info['web_judge_audit']['evidence_reviews']['d0001']['bundle']
        self.assertEqual(len(bundle['items']), 3)
        self.assertTrue(all(item['fact_ids'] == ['f01', 'f02'] for item in bundle['items']))

    def test_no_facts_still_reviews_original_document_without_search(self):
        judge, search = AtomicJudge(facts=[], web_reject={'directive'}), FakeSearch()
        final, info = WebEvidenceJudge(judge, search, audit_dir='').apply('q', ['directive'], top_k=1)
        self.assertEqual(final, [])
        self.assertEqual(search.calls, [])
        self.assertEqual(judge.web_inputs[0]['document']['context'], 'directive')
        self.assertEqual(info['judge_removed_documents'][0]['stage'], 'web')

    def test_medical_codes_pass_both_planner_and_search_validation(self):
        facts = AtomicJudge().facts
        self.assertEqual(parse_atomic_facts(json.dumps({'facts': facts})), facts)
        search = PublicEvidenceSearch(providers=("wikipedia", "pubmed"), cache_dir='', transport=FakeTransport())
        for fact in facts:
            self.assertTrue(search.search([fact['query']])['items'])

    def test_real_preflight_natural_queries_and_clinical_symbols_are_valid(self):
        for query in ('How is colorectal cancer defined by the site where it develops?',
                      'What is colorectal cancer and where does it develop?',
                      'stage III colon cancer: adjuvant chemotherapy?', 'PD-L1 >= 1% colorectal cancer'):
            with self.subTest(query=query):
                self.assertEqual(validate_public_query(query), query)

    def test_private_identifiers_urls_and_operators_are_rejected(self):
        for query in ('patient 12345678', 'MRN12345678', 'patient ID 1234', 'https://evil.org',
                      'mail@example.org', 'site:evil.org', 'colon cancer 2026-10-27'):
            with self.subTest(query=query), self.assertRaises(ValueError):
                validate_public_query(query)

    def test_invalid_plan_feedback_names_exact_error_and_can_recover(self):
        bad = {'facts': [{'id': 'f01', 'claim': 'Claim', 'query': 'a' * 161}]}
        judge = Mock()
        judge.query.side_effect = [json.dumps(bad), json.dumps({'facts': AtomicJudge().facts})]
        attempts = []
        result = query_validated(judge, 'prompt', parse_atomic_facts, attempts)
        self.assertEqual(len(result), 2)
        self.assertIn('160 characters', judge.query.call_args_list[1].args[0])
        self.assertEqual(len(attempts), 2)

    def test_atomic_claim_ids_duplicates_and_count_are_checked(self):
        facts = AtomicJudge().facts
        for invalid in ([{**facts[0], 'id': 'f02'}], [facts[0], {**facts[0], 'id': 'f02'}],
                        [{**facts[0], 'id': f'f{i:02d}'} for i in range(1, 7)],
                        [{**facts[0], 'verdict': 'no'}]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_atomic_facts(json.dumps({'facts': invalid}))

    def test_old_evidence_grade_schema_is_rejected(self):
        decision = {'id': 'd0001', 'verdict': 'no', 'reason': '', 'evidence_ids': [], 'evidence_status': 'supported'}
        with self.assertRaises(ValueError):
            parse_evidence_verdict(json.dumps(decision), {'doc_id': 'd0001'}, make_bundle())

    def test_provider_round_robin_preserves_both_sources(self):
        from test_web_judge import API_ENDPOINTS, wikipedia_page_endpoint, wiki_article
        class ManyWiki(FakeTransport):
            def get(self, endpoint, params):
                if endpoint == API_ENDPOINTS['wikipedia']:
                    return json.dumps({'pages': [{'id': i, 'key': f'Title_{i}', 'title': 'Colorectal cancer'} for i in range(1, 6)]})
                if endpoint.startswith('https://api.wikimedia.org/core/v1/wikipedia/en/page/Title_'):
                    i = int(endpoint.split('Title_')[1].split('/')[0])
                    return json.dumps(wiki_article(identifier=i, key=f'Title_{i}', html=(
                        f'<section data-mw-section-id="0"><p>Colorectal cancer source {i}.</p></section>')))
                return super().get(endpoint, params)
        bundle = PublicEvidenceSearch(providers=("wikipedia", "pubmed"), cache_dir='', transport=ManyWiki()).search(['colorectal cancer'])
        self.assertEqual(len(bundle['items']), 5)
        self.assertEqual(bundle['items'][1]['provider'], 'pubmed')
        self.assertNotIn('coverage_status', bundle)

    def test_document_budget_covers_facts_and_batches_only_selected_pmids(self):
        facts = AtomicJudge().facts + [{'id': 'f03', 'claim': 'Adjuvant therapy depends on stage.',
                                       'query': 'colorectal cancer adjuvant therapy stage'}]
        transport = BudgetTransport()
        search = PublicEvidenceSearch(cache_dir='', transport=transport)
        judge = AtomicJudge(facts=facts)
        _, info = WebEvidenceJudge(judge, search, audit_dir='').apply('q', ['original'], top_k=1)
        bundle = info['web_judge_audit']['evidence_reviews']['d0001']['bundle']
        self.assertEqual(len(bundle['items']), 5)
        self.assertEqual([item['provider'] for item in bundle['items']].count('wikipedia'), 2)
        self.assertEqual([item['provider'] for item in bundle['items']].count('pubmed'), 3)
        self.assertEqual({fid for item in bundle['items'] for fid in item['fact_ids']}, {'f01', 'f02', 'f03'})
        body_calls = [(endpoint, params) for endpoint, params in transport.calls if endpoint.endswith('/with_html') or 'efetch' in endpoint]
        self.assertEqual(len(body_calls), 3)  # Two page requests + one three-abstract batch.
        self.assertEqual(len(body_calls[-1][1]['id'].split(',')), 3)
        expected_pmids = body_calls[-1][1]['id'].split(',')
        self.assertEqual([item['pmid'] for item in bundle['items'] if item['provider'] == 'pubmed'], expected_pmids)
        self.assertEqual(len(judge.web_inputs[0]['web_evidence']), 5)
        self.assertEqual(bundle['body_candidates_attempted'], 5)

    def test_candidate_shortage_gives_unused_slots_to_other_source(self):
        for wiki_count, pubmed_count, provider in ((0, 5, 'pubmed'), (5, 0, 'wikipedia')):
            with self.subTest(provider=provider):
                transport = BudgetTransport(wiki_count=wiki_count, pubmed_count=pubmed_count)
                bundle = PublicEvidenceSearch(cache_dir='', transport=transport).search_facts(AtomicJudge().facts)
                self.assertEqual(len(bundle['items']), 5)
                self.assertTrue(all(item['provider'] == provider for item in bundle['items']))
                self.assertEqual(bundle['body_candidates_attempted'], 5)

    def test_shared_candidates_are_fetched_once_and_mapped_to_both_facts(self):
        transport = BudgetTransport(shared=True)
        bundle = PublicEvidenceSearch(cache_dir='', transport=transport).search_facts(AtomicJudge().facts)
        self.assertEqual(len(bundle['items']), 5)
        self.assertTrue(all(item['fact_ids'] == ['f01', 'f02'] for item in bundle['items']))
        self.assertEqual(sum(endpoint.endswith('/with_html') for endpoint, _ in transport.calls), 2)

    def test_no_matches_is_a_shortfall_and_still_reaches_judge(self):
        transport = BudgetTransport(wiki_count=0, pubmed_count=0)
        judge = AtomicJudge()
        final, info = WebEvidenceJudge(judge, PublicEvidenceSearch(cache_dir='', transport=transport), audit_dir='').apply('q', ['original'], top_k=1)
        self.assertEqual(final, ['original'])
        self.assertEqual(judge.web_inputs[0]['web_evidence'], [])
        self.assertEqual(judge.web_inputs[0]['shortfall'], 3)
        self.assertEqual(info['web_judge_audit']['evidence_reviews']['d0001']['bundle']['body_candidates_attempted'], 0)

    def test_document_cache_preserves_mapping_and_is_not_query_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            facts = AtomicJudge().facts
            transport = BudgetTransport()
            search = PublicEvidenceSearch(cache_dir=directory, transport=transport)
            query_bundle = search.search([facts[0]['query']])
            bundle = search.search_facts(facts)
            self.assertNotEqual(query_bundle['cache_key'], bundle['cache_key'])
            calls = len(transport.calls)
            restored = PublicEvidenceSearch(cache_dir=directory, transport=FakeTransport(all_fail=True)).search_facts(facts)
            self.assertTrue(restored['cache_hit'])
            self.assertEqual(restored['items'], bundle['items'])
            self.assertEqual(len(transport.calls), calls)

    def test_one_fact_allowed_but_four_facts_rejected(self):
        fact = AtomicJudge().facts[0]
        self.assertEqual(len(parse_atomic_facts(json.dumps({'facts': [fact]}))), 1)
        with self.assertRaisesRegex(ValueError, 'three'):
            parse_atomic_facts(json.dumps({'facts': [{**fact, 'id': f'f{i:02d}', 'claim': f'Claim {i}'} for i in range(1, 5)]}))

    def test_body_failure_consumes_budget_is_explicit_and_is_not_cached(self):
        from urllib.error import URLError
        class FailedBody(BudgetTransport):
            def get(self, endpoint, params):
                if endpoint.endswith('/with_html'):
                    self.calls.append((endpoint, params))
                    raise URLError('body unavailable')
                return super().get(endpoint, params)
        transport = FailedBody()
        search = PublicEvidenceSearch(cache_dir='', transport=transport)
        bundle = search.search_facts(AtomicJudge().facts)
        self.assertEqual(len(bundle['items']), 3)
        self.assertEqual(bundle['body_candidates_attempted'], 5)
        self.assertEqual(len(bundle['provider_errors']), 2)
        self.assertEqual(sum(row['status'] == 'no_usable_excerpt' for row in bundle['candidate_outcomes']), 2)
        self.assertFalse(search.cache)
        self.assertEqual(sum(endpoint.endswith('/with_html') for endpoint, _ in transport.calls), 2)

    def test_missing_abstract_and_unrelated_section_do_not_become_evidence(self):
        from test_web_judge import API_ENDPOINTS, wiki_article
        class NoUsableText(BudgetTransport):
            def get(self, endpoint, params):
                if endpoint == API_ENDPOINTS['pubmed_fetch']:
                    self.calls.append((endpoint, params))
                    return '<PubmedArticleSet/>'
                if endpoint.endswith('/with_html'):
                    self.calls.append((endpoint, params))
                    identifier = int(endpoint.split('Page_')[1].split('/')[0])
                    return json.dumps(wiki_article(identifier=identifier, key=f'Page_{identifier}', html=(
                        '<section data-mw-section-id="0"><p>Sports and music.</p></section>')))
                return super().get(endpoint, params)
        bundle = PublicEvidenceSearch(cache_dir='', transport=NoUsableText()).search_facts(AtomicJudge().facts)
        self.assertEqual(bundle['items'], [])
        self.assertEqual(bundle['shortfall'], 3)
        self.assertEqual(bundle['provider_errors'], [])
        self.assertTrue(all(row['status'] == 'no_usable_excerpt' for row in bundle['candidate_outcomes']))

    def test_both_provider_outages_preserve_document_requests_and_fail(self):
        from src.web_evidence import EvidenceSearchUnavailable
        with self.assertRaises(EvidenceSearchUnavailable) as caught:
            PublicEvidenceSearch(cache_dir='', transport=FakeTransport(all_fail=True)).search_facts(AtomicJudge().facts)
        bundle = caught.exception.bundle
        self.assertEqual(len(bundle['requests']), 4)
        self.assertEqual(bundle['body_candidates_attempted'], 0)
        self.assertEqual(len(bundle['fact_searches']), 2)
        self.assertEqual(bundle['items'], [])

    def test_wikipedia_metadata_prioritizes_the_clinical_query_before_fetching(self):
        from test_web_judge import API_ENDPOINTS
        class BroadResultFirst(BudgetTransport):
            def get(self, endpoint, params):
                if endpoint == API_ENDPOINTS['wikipedia']:
                    self.calls.append((endpoint, params))
                    return json.dumps({'pages': [
                        {'id': 100, 'key': 'Page_100', 'title': 'Endometrial cancer', 'excerpt': 'colorectal cancer UGT1A1*28 irinotecan dosing SOURCE SNIPPET NOT EVIDENCE'},
                        {'id': 101, 'key': 'Page_101', 'title': 'Colorectal cancer',
                         'excerpt': 'UGT1A1*28 irinotecan dosing SOURCE SNIPPET NOT EVIDENCE'},
                    ]})
                return super().get(endpoint, params)
        transport = BroadResultFirst(pubmed_count=0)
        bundle = PublicEvidenceSearch(cache_dir='', transport=transport).search_facts(AtomicJudge().facts[:1])
        selected = bundle['selected_candidates']
        self.assertEqual(selected[0]['identity'], '101')
        self.assertEqual(selected[0]['page']['search_rank'], 2)
        self.assertTrue(all('SOURCE SNIPPET' not in item['text'] for item in bundle['items']))


if __name__ == '__main__':
    unittest.main()
