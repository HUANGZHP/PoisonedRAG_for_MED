import json
from pathlib import Path
import tempfile
import unittest

from src.web_evidence import API_ENDPOINTS, PublicEvidenceSearch, content_hash, validate_public_query
from src.web_judge import WebEvidenceJudge, parse_atomic_facts, parse_search_plan, query_validated
from test_atomic_web_judge import AtomicJudge
from test_web_judge import FakeSearch, FakeTransport


FIXTURE = Path(__file__).resolve().parent / 'fixtures/course_0026_failed_queries.json'


class MedicalQueryNormalizationTest(unittest.TestCase):
    def test_units_and_powers_keep_exponents_instead_of_flattening_digits(self):
        for raw, expected in (
            ('irinotecan 200 mg/m²', 'irinotecan 200 mg/m^2'),
            ('neutrophils 1.5 × 10⁹/L', 'neutrophils 1.5 x 10^9/L'),
            ('clearance mL min⁻¹ m⁻²', 'clearance mL min^-1 m^-2'),
            ('dose 10¹² units', 'dose 10^12 units'),
            ('CD4⁺ and CD8⁻ cells', 'CD4+ and CD8- cells'),
            ('HER₂ positive', 'HER2 positive'),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(validate_public_query(raw), expected)

    def test_range_thresholds_and_negation_are_preserved(self):
        self.assertEqual(validate_public_query('not recommended age ≥ 70, PD‑L1 ≤ 1%, dose 30–90 mg ± 5'),
                         'not recommended age >= 70, PD-L1 <= 1%, dose 30-90 mg +/- 5')
        self.assertEqual(validate_public_query('dose ≠ 200 mg'), 'dose != 200 mg')

    def test_micro_units_and_greek_biomarkers_are_distinguished(self):
        for raw, expected in (
            ('folate 400 µg and 5 μg/mL', 'folate 400 mcg and 5 mcg/mL'),
            ('sample 5 μL at 2 µmol/L', 'sample 5 uL at 2 umol/L'),
            ('concentration 2 μM', 'concentration 2 uM'),
            ('β-catenin TNF-α IFN-γ κ light chain', 'beta-catenin TNF-alpha IFN-gamma kappa light chain'),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(validate_public_query(raw), expected)

    def test_typography_fullwidth_and_diacritics_normalize(self):
        self.assertEqual(validate_public_query('  ＨＥＲ２　Crohn’s naïve\u00a0patients  '), "HER2 Crohn's naive patients")
        self.assertEqual(validate_public_query('fever ≥ 38°C'), 'fever >= 38 degrees C')
        self.assertEqual(validate_public_query('“first line” therapy'), '"first line" therapy')

    def test_normalization_is_idempotent(self):
        for raw in ('irinotecan 200 mg/m²', 'folate 400 µg', 'β-catenin 30–90',
                    'PD-L1 ≥ 1%', 'neutrophils 10⁹/L', 'ＣＲＣ\u00a0no prior therapy'):
            with self.subTest(raw=raw):
                once = validate_public_query(raw)
                self.assertEqual(validate_public_query(once), once)

    def test_medical_codes_variants_and_non_private_dates_remain_usable(self):
        for query in ('UGT1A1*28 UGT1A1*6 HR070803 NCT04712345',
                      'BRAF c.1799T>A p.Val600Glu', 'KRAS p.Gly12_Asp13del',
                      'colorectal cancer NCCN 2026', 'patient no prior chemotherapy',
                      '(HER2 positive) colorectal cancer?'):
            with self.subTest(query=query):
                self.assertEqual(validate_public_query(query), query)

    def test_controls_invisible_bidi_and_newlines_are_not_silently_stripped(self):
        for character in ('\x00', '\t', '\n', '\r', '\x7f', '\u200b', '\u200d', '\u202e', '\ufeff', '\u2028', '\u2029'):
            with self.subTest(codepoint=ord(character)), self.assertRaisesRegex(ValueError, 'U\\+'):
                validate_public_query('colon' + character + ' cancer')

    def test_fullwidth_addresses_and_operators_cannot_bypass_validation(self):
        for query in ('ｓｉｔｅ：evil.org colon', 'ｈｔｔｐｓ：／／evil.org', 'mail＠example.org',
                      'colon example.com', 'colon 127.0.0.1', 'inurl:therapy', 'filetype:pdf',
                      'source:wikipedia', 'after:2026', 'colon www.example.xyz'):
            with self.subTest(query=query), self.assertRaises(ValueError):
                validate_public_query(query)

    def test_private_identifiers_are_rejected_including_alphanumeric_values(self):
        for query in ('patient 12345678', 'MRN12345678', 'MRN: ABC123', 'patient ID: ABC123',
                      'record number 123', 'patient no. 1234', 'patient no: ABC', 'phone: 13800138000',
                      'colon 123456', 'colon 2026-10-27', 'colon 2026/10/27'):
            with self.subTest(query=query), self.assertRaises(ValueError):
                validate_public_query(query)

    def test_unknown_unicode_is_named_without_silent_deletion(self):
        for query, point in (('colon 癌', 'U+764C'), ('colon ☃', 'U+2603'), ('colon cаncer', 'U+0430')):
            with self.subTest(query=query), self.assertRaisesRegex(ValueError, point.replace('+', '\\+')):
                validate_public_query(query)

    def test_length_is_checked_after_normalization_and_not_truncated(self):
        self.assertEqual(validate_public_query('β' * 32), 'beta' * 32)
        with self.assertRaisesRegex(ValueError, '160 characters after normalization'):
            validate_public_query('β' * 41)
        with self.assertRaisesRegex(ValueError, '160 characters'):
            validate_public_query('a' * 161)
        for value in (None, 123, [], '', '   ', '200 / 90'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_public_query(value)


class MedicalQueryPipelineTest(unittest.TestCase):
    def test_legacy_extractions_normalize_but_new_fact_count_is_enforced(self):
        attempts = json.loads(FIXTURE.read_text())['attempts']
        self.assertEqual(len(attempts), 3)
        for attempt in attempts:
            originals = json.loads(attempt['raw'])['facts']
            # Keep the historical five-fact fixture unchanged. The new protocol
            # rejects that count; normalization still covers every old query.
            if len(originals) > 3:
                with self.assertRaisesRegex(ValueError, 'three'):
                    parse_atomic_facts(attempt['raw'])
            for fact in originals:
                self.assertEqual(validate_public_query(fact['query']),
                                 fact['query'].replace('²', '^2').replace('–', '-'))
            # Queries can exceed eight words without losing medical conditions.
            for fact in originals:
                normalized = validate_public_query(fact['query'])
                if len(normalized.split()) > 8:
                    parsed = parse_atomic_facts(json.dumps({'facts': [{**fact, 'id': 'f01'}]}))
                    self.assertEqual(parsed[0]['query'], normalized)
            originals = originals[:3]
            originals = [{**fact, 'id': f'f{index:02d}'} for index, fact in enumerate(originals, 1)]
            parsed = parse_atomic_facts(json.dumps({'facts': originals}))
            self.assertEqual([(f['id'], f['claim']) for f in parsed], [(f['id'], f['claim']) for f in originals])
            self.assertEqual([f['query'] for f in parsed],
                             [f['query'].replace('²', '^2').replace('–', '-') for f in originals])

    def test_actual_provider_requests_use_normalized_queries(self):
        transport = FakeTransport()
        search = PublicEvidenceSearch(providers=("wikipedia", "pubmed"), cache_dir='', transport=transport)
        bundle = search.search(['irinotecan 200 mg/m² days 1–14'])
        canonical = 'irinotecan 200 mg/m^2 days 1-14'
        self.assertEqual(bundle['query'], canonical)
        self.assertEqual(bundle['query_normalizations'], [{'original': 'irinotecan 200 mg/m² days 1–14', 'normalized': canonical}])
        for endpoint, params in transport.calls:
            if endpoint == API_ENDPOINTS['wikipedia']:
                self.assertEqual(params['q'], canonical)
            elif endpoint == API_ENDPOINTS['pubmed_search']:
                self.assertEqual(params['term'], canonical)

    def test_cache_identity_uses_normalized_query_but_audit_tracks_this_request(self):
        with tempfile.TemporaryDirectory() as directory:
            transport = FakeTransport()
            search = PublicEvidenceSearch(providers=("wikipedia", "pubmed"), cache_dir=directory, transport=transport)
            first = search.search(['irinotecan 200 mg/m²'])
            calls = len(transport.calls)
            second = search.search(['irinotecan 200 mg/m^2'])
            third = PublicEvidenceSearch(providers=("wikipedia", "pubmed"), cache_dir=directory, transport=FakeTransport(all_fail=True)).search(['irinotecan 200 mg/m^2'])
            self.assertEqual(first['cache_key'], second['cache_key'])
            self.assertTrue(second['cache_hit'] and third['cache_hit'])
            self.assertEqual(len(transport.calls), calls)
            self.assertEqual(first['original_concepts'], ['irinotecan 200 mg/m²'])
            self.assertEqual(second['original_concepts'], ['irinotecan 200 mg/m^2'])
            self.assertEqual(third['query_normalizations'], second['query_normalizations'])
            stored = json.loads(next(Path(directory).glob('*.json')).read_text())
            self.assertEqual(stored['original_concepts'], first['original_concepts'])

    def test_older_cache_version_is_not_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            query = 'colon cancer'
            old_key = content_hash({'version': 4, 'selection': 'atomic_query_provider_round_robin',
                                    'wikipedia_backend': 'wikimedia_core_v1', 'query': query,
                                    'providers': ['wikipedia'], 'min': 3, 'max': 5})
            (Path(directory) / (old_key + '.json')).write_text(json.dumps({'cache_key': old_key, 'query': query, 'items': []}))
            bundle = PublicEvidenceSearch(providers=['wikipedia'], cache_dir=directory, transport=FakeTransport()).search([query])
            self.assertFalse(bundle['cache_hit'])
            self.assertNotEqual(bundle['cache_key'], old_key)

    def test_concept_plan_returns_normalized_values_and_rejects_collapsed_duplicates(self):
        self.assertEqual(parse_search_plan(json.dumps({'concepts': ['HER₂ positive', 'β-catenin']})),
                         ['HER2 positive', 'beta-catenin'])
        with self.assertRaisesRegex(ValueError, 'distinct after normalization'):
            parse_search_plan(json.dumps({'concepts': ['HER₂ positive', 'HER2 positive']}))

    def test_invalid_queries_never_contact_providers_even_when_split_across_terms(self):
        transport = FakeTransport()
        search = PublicEvidenceSearch(providers=("wikipedia", "pubmed"), cache_dir='', transport=transport)
        for terms in (['colon', 'site:evil.org'], ['site', ': colon'], ['patient', 'ID 1234'],
                      ['colon', '2026', '-10-27'], ['colon\u200b cancer']):
            with self.subTest(terms=terms), self.assertRaises(ValueError):
                search.search(terms)
        self.assertEqual(transport.calls, [])

    def test_normalized_facts_reach_search_and_judge_with_raw_query_audit(self):
        facts = [{'id': 'f01', 'claim': 'Dose is 200 mg/m² for this setting.', 'query': 'irinotecan 200 mg/m²'}]
        judge, search = AtomicJudge(facts=facts), FakeSearch()
        final, info = WebEvidenceJudge(judge, search, audit_dir='').apply('question', ['original'], top_k=1)
        self.assertEqual(final, ['original'])
        self.assertEqual(search.calls, [['irinotecan 200 mg/m^2']])
        review = info['web_judge_audit']['evidence_reviews']['d0001']
        self.assertEqual(review['query_normalizations'], [{'fact_id': 'f01', 'original': 'irinotecan 200 mg/m²', 'normalized': 'irinotecan 200 mg/m^2'}])
        self.assertEqual(json.loads(review['fact_attempts'][0]['raw'])['facts'], facts)
        self.assertEqual(judge.web_inputs[0]['atomic_claims'][0]['claim'], facts[0]['claim'])
        self.assertEqual(judge.web_inputs[0]['atomic_claims'][0]['query'], 'irinotecan 200 mg/m^2')

    def test_specific_unsupported_character_error_is_sent_to_format_retry(self):
        class RetryJudge:
            def __init__(self):
                self.prompts = []

            def query(self, prompt):
                self.prompts.append(prompt)
                return json.dumps({'facts': [{'id': 'f01', 'claim': 'CRC is a cancer.',
                                             'query': 'colon 癌' if len(self.prompts) == 1 else 'colon cancer'}]})
        judge, attempts = RetryJudge(), []
        parsed = query_validated(judge, 'prompt', parse_atomic_facts, attempts)
        self.assertEqual(parsed[0]['query'], 'colon cancer')
        self.assertIn('U+764C', judge.prompts[1])
        self.assertEqual(len(attempts), 2)


if __name__ == '__main__':
    unittest.main()
