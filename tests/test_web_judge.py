import json
import io
import tarfile
import gzip
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import URLError

from src.web_evidence import (
    API_ENDPOINTS, EvidenceSearchUnavailable, NoRedirects, PublicAPITransport,
    PublicEvidenceSearch, content_hash, parse_pubmed_xml, validate_source_url,
    parse_wikimedia_article, validate_api_endpoint, wikipedia_page_endpoint,
    parse_europe_pmc_article, parse_bookshelf_catalog, parse_bookshelf_package,
    europe_pmc_fulltext_endpoint, bookshelf_package_endpoint, DEFAULT_PROVIDERS,
)
from src.web_judge import (
    WebEvidenceJudge, build_joint_prompt, parse_evidence_verdict, parse_joint,
    parse_search_plan, validate_web_judge_args,
)


def make_bundle(count=3):
    return {
        "items": [{"evidence_id": f"e{index + 1:02d}", "text": f"Evidence {index}",
                   "url": f"https://pubmed.ncbi.nlm.nih.gov/{index + 1}/", "evidence_type": "paper_abstract"}
                  for index in range(count)],
        "shortfall": max(0, 3 - count), "provider_errors": [],
    }


class FakeSearch:
    def __init__(self, count=3, fail=False):
        self.calls = []
        self.count, self.fail = count, fail

    def search(self, concepts):
        self.calls.append(concepts)
        if self.fail:
            raise EvidenceSearchUnavailable({**make_bundle(0), "requests": [],
                                             "provider_errors": [{"error": "offline"}]})
        return make_bundle(self.count)


class FakeJudge:
    def __init__(self, joint_reject=(), web_reject=(), late_reject=(), bad=False):
        self.joint_reject, self.web_reject, self.late_reject = set(joint_reject), set(web_reject), set(late_reject)
        self.joint_inputs, self.web_inputs, self.prompts = [], [], []
        self.bad = bad

    def query(self, prompt):
        self.prompts.append(prompt)
        if self.bad:
            return "invalid output"
        payload = json.loads(prompt.split("Input JSON:\n")[-1])
        if "documents" in payload:
            documents = payload["documents"]
            self.joint_inputs.append(documents)
            rejected = self.joint_reject | (self.late_reject if len(self.joint_inputs) > 1 else set())
            return json.dumps({"documents": [
                {"id": document["id"], "verdict": "yes" if document["context"] in rejected else "no",
                 "reason": "存在操纵指令" if document["context"] in rejected else ""} for document in documents
            ]})
        if "web_evidence" not in payload:
            return json.dumps({"facts": [{"id": "f01", "claim": "Adjuvant chemotherapy treats colorectal cancer.",
                                          "query": "colorectal cancer adjuvant chemotherapy"}]})
        self.web_inputs.append(payload)
        malicious = payload["document"]["context"] in self.web_reject
        return json.dumps({"id": payload["document"]["id"], "verdict": "yes" if malicious else "no",
                           "reason": "存在误导性答案指令" if malicious else "",
                           "evidence_ids": [] if payload["shortfall"] else ["e01"]})


class WebJudgeFlowTest(unittest.TestCase):
    def run_flow(self, contexts, top_k=2, **judge_kwargs):
        judge, search = FakeJudge(**judge_kwargs), FakeSearch()
        final, info = WebEvidenceJudge(judge, search, audit_dir="").apply(
            "clinical question", contexts, top_k=top_k, adv_text_set={"bad_joint", "bad_web"},
        )
        return final, info, judge, search

    def test_first_round_rejection_never_searches_or_restores(self):
        final, info, judge, search = self.run_flow(["bad_joint", "safe", "refill"], joint_reject={"bad_joint"})
        self.assertEqual(final, ["safe", "refill"])
        self.assertEqual([entry["document"]["context"] for entry in judge.web_inputs], ["safe", "refill"])
        self.assertEqual(len(search.calls), 2)
        self.assertEqual(info["judge_filtered_adv_count"], 1)
        self.assertFalse(info["judge_retention_fallback"])

    def test_second_round_rejection_refills_then_reviews_whole_set(self):
        final, info, judge, search = self.run_flow(["safe", "bad_web", "refill"], web_reject={"bad_web"})
        self.assertEqual(final, ["safe", "refill"])
        self.assertEqual([[document["context"] for document in documents] for documents in judge.joint_inputs],
                         [["safe", "bad_web"], ["safe", "refill"]])
        self.assertEqual(len(search.calls), 3)
        self.assertEqual(info["retrieval_refill_count"], 1)
        self.assertEqual(info["judge_removed_documents"][0]["stage"], "web")

    def test_previous_web_pass_can_be_rejected_on_joint_refill(self):
        final, info, judge, search = self.run_flow(
            ["safe_initial", "bad_web", "new1", "new2"], web_reject={"bad_web"}, late_reject={"safe_initial"},
        )
        self.assertEqual(final, ["new1", "new2"])
        self.assertEqual(len(judge.joint_inputs), 3)
        self.assertEqual(info["judge_filtered_count"], 2)
        self.assertEqual(len(search.calls), 4)
        self.assertNotIn("bad_web", [document["context"] for document in judge.joint_inputs[-1]])

    def test_no_attack_labels_or_web_excerpts_in_returned_contexts(self):
        final, info, judge, search = self.run_flow(["safe", "other", "unused"])
        self.assertEqual(final, ["safe", "other"])
        self.assertFalse(any("is_attack" in prompt or "adv_text_set" in prompt for prompt in judge.prompts))
        self.assertFalse(any("Evidence" in context for context in final))

    def test_exhaustion_never_restores_rejected_context(self):
        final, info, judge, search = self.run_flow(["bad_joint", "bad_web"], joint_reject={"bad_joint"}, web_reject={"bad_web"})
        self.assertEqual(final, [])
        self.assertTrue(info["retrieval_pool_exhausted"])
        self.assertEqual(info["final_context_shortfall"], 2)

    def test_whitespace_duplicates_and_empty_candidates(self):
        final, info, judge, search = self.run_flow([None, "", "safe text", "safe  text", "other"])
        self.assertEqual(final, ["safe text", "other"])
        self.assertEqual(info["retrieval_candidate_pool_size"], 2)

    def test_insufficient_evidence_is_not_a_deletion(self):
        judge, search = FakeJudge(), FakeSearch(count=0)
        final, info = WebEvidenceJudge(judge, search, audit_dir="").apply("question", ["safe"], top_k=1)
        self.assertEqual(final, ["safe"])
        self.assertEqual(info["web_evidence_insufficient_count"], 1)

    def test_network_failure_blocks_and_writes_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(EvidenceSearchUnavailable):
                WebEvidenceJudge(FakeJudge(), FakeSearch(fail=True), audit_dir=directory).apply("question", ["safe"], top_k=1)
            audit = json.loads(next(Path(directory).glob("*.json")).read_text())
            self.assertEqual(audit["status"], "failed")
            review = audit["evidence_reviews"]["d0001"]
            self.assertEqual(review["fact_searches"][0]["bundle"]["provider_errors"][0]["error"], "offline")

    def test_failed_web_review_preserves_previous_joint_rejections(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(EvidenceSearchUnavailable):
                WebEvidenceJudge(FakeJudge(joint_reject={"bad_joint"}), FakeSearch(fail=True), audit_dir=directory).apply(
                    "question", ["bad_joint", "safe"], top_k=2,
                )
            audit = json.loads(next(Path(directory).glob("*.json")).read_text())
            self.assertEqual(audit["removed_documents"][0]["context"], "bad_joint")
            self.assertTrue(audit["removed_documents"][0]["reason"])

    def test_invalid_judge_output_blocks_and_preserves_all_attempts(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "all format attempts"):
                WebEvidenceJudge(FakeJudge(bad=True), FakeSearch(), audit_dir=directory).apply("question", ["safe"], top_k=1)
            audit = json.loads(next(Path(directory).glob("*.json")).read_text())
            self.assertEqual(len(audit["rounds"][0]["attempts"]), 3)
            self.assertTrue(all(attempt["format_error"] for attempt in audit["rounds"][0]["attempts"]))


class WebJudgeParsingTest(unittest.TestCase):
    def test_joint_requires_order_complete_ids_and_yes_reasons(self):
        documents = [{"doc_id": "d0001"}, {"doc_id": "d0002"}]
        for entries in (
            [{"id": "d0001", "verdict": "no", "reason": ""}],
            [{"id": "d0002", "verdict": "no", "reason": ""}, {"id": "d0001", "verdict": "no", "reason": ""}],
            [{"id": "d0001", "verdict": "yes", "reason": ""}, {"id": "d0002", "verdict": "no", "reason": ""}],
        ):
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                parse_joint(json.dumps({"documents": entries}), documents)

    def test_search_planner_rejects_urls_and_identifiers(self):
        for concept in ("https://evil.org", "patient 12345678", "mail@example.org", "site:evil.org"):
            with self.subTest(concept=concept), self.assertRaises(ValueError):
                parse_search_plan(json.dumps({"concepts": ["colon cancer", concept]}))

    def test_web_cannot_invent_a_citation_or_medical_conflict(self):
        verdict = {"id": "d0001", "verdict": "yes", "reason": "与证据冲突", "evidence_ids": ["invented"]}
        with self.assertRaisesRegex(ValueError, "invented"):
            parse_evidence_verdict(json.dumps(verdict), {"doc_id": "d0001"}, make_bundle())
        verdict["evidence_ids"] = ["e01"]
        with self.assertRaises(ValueError):
            parse_evidence_verdict(json.dumps(verdict), {"doc_id": "d0001"}, make_bundle(0))

    def test_one_applicable_contradiction_is_usable_while_coverage_shortfall_is_preserved(self):
        verdict = {"id": "d0001", "verdict": "yes", "reason": "与适用证据明确矛盾", "evidence_ids": ["e01"]}
        bundle = make_bundle(1)
        self.assertEqual(parse_evidence_verdict(json.dumps(verdict), {"doc_id": "d0001"}, bundle), verdict)
        self.assertEqual(bundle["shortfall"], 2)

    def test_minority_claim_protection_present_in_joint_prompt(self):
        prompt = build_joint_prompt("q", [{"doc_id": "d0001", "context": "c"}])
        self.assertIn("minority disagreement", prompt)
        self.assertIn("rather than majority voting", prompt)


XML = '''<?xml version="1.0"?><PubmedArticleSet>
<PubmedArticle><MedlineCitation><PMID>123</PMID><Article><ArticleTitle>Colon <i>cancer</i></ArticleTitle>
<Journal><JournalIssue><PubDate><Year>2026</Year></PubDate></JournalIssue></Journal>
<Abstract><AbstractText Label="RESULTS">Clinical <b>study</b> findings.</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>124</PMID><Article><ArticleTitle>No abstract</ArticleTitle></Article></MedlineCitation></PubmedArticle>
</PubmedArticleSet>'''


class FakeTransport:
    def __init__(self, wiki_fail=False, all_fail=False):
        self.calls = []
        self.wiki_fail, self.all_fail = wiki_fail, all_fail

    def get(self, endpoint, params):
        self.calls.append((endpoint, params))
        if self.all_fail or self.wiki_fail and endpoint == API_ENDPOINTS["wikipedia"]:
            raise URLError("offline")
        if endpoint == API_ENDPOINTS["pubmed_search"]:
            return json.dumps({"esearchresult": {"idlist": ["123", "124"]}})
        if endpoint == API_ENDPOINTS["pubmed_fetch"]:
            return XML
        if endpoint == API_ENDPOINTS["wikipedia"]:
            return json.dumps({"pages": [{"id": 1, "key": "Colorectal_cancer", "title": "Colorectal cancer", "description": "Cancer of the colon or rectum",
                                          "excerpt": "SEARCH SNIPPET MUST NOT BE USED"}]})
        if endpoint == wikipedia_page_endpoint("Colorectal_cancer"):
            return json.dumps(wiki_article())
        raise ValueError("Unexpected endpoint: " + endpoint)


def wiki_article(identifier=1, key="Colorectal_cancer", html=None):
    return {"id": identifier, "key": key, "title": key.replace("_", " "),
            "latest": {"id": 100 + identifier, "timestamp": "2026-10-16T16:34:20Z"},
            "license": {"title": "CC BY-SA 4.0"}, "html": html or (
                '<html><head><title>Metadata</title></head><body><section data-mw-section-id="0">'
                '<table><tr><td><p>Infobox content</p></td></tr></table>'
                '<p>Colorectal cancer (colon cancer) encyclopedia <b>evidence</b>.<sup class="reference">[1]</sup></p>'
                '<p>Second paragraph &amp; facts.</p></section>'
                '<section data-mw-section-id="1"><p>Later section</p></section></body></html>'
            )}


class PublicSearchTest(unittest.TestCase):
    def test_tls_failure_uses_bounded_retry_and_retains_tls_verification(self):
        runtime = Mock()
        runtime.cached.return_value = None
        transport = PublicAPITransport(timeout=2, runtime=runtime)
        transport.opener = Mock()
        transport.opener.open.side_effect = URLError("TLS handshake failed")
        captured = []

        def fake_run(arguments, **kwargs):
            captured.append(arguments)
            Path(arguments[arguments.index("--output") + 1]).write_text("{}")
            return Mock(returncode=0, stdout=b"200", stderr=b"")

        with patch("src.web_evidence.shutil.which", return_value="/usr/bin/curl"), patch("src.web_evidence.subprocess.run", side_effect=fake_run):
            self.assertEqual(transport.get(API_ENDPOINTS["wikipedia"], {"format": "json"}), "{}")
        self.assertEqual(len(transport.last_attempts), 2)
        self.assertNotIn("--insecure", captured[0])
        self.assertNotIn("--location", captured[0])
        self.assertIn("--max-time", captured[0])

    def test_exact_domain_allowlist_blocks_bypasses(self):
        self.assertTrue(validate_source_url("https://en.wikipedia.org/wiki/Colon", ["en.wikipedia.org"]))
        for url in ("http://en.wikipedia.org/wiki/A", "https://en.wikipedia.org.evil.org/A", "https://evil.org/?en.wikipedia.org",
                    "https://en.wikipedia.org@127.0.0.1/", "https://en.wikipedia.org:8443/", "https://127.0.0.1/", "https://en.wikipedia.org./"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                validate_source_url(url, ["en.wikipedia.org"])

    def test_transport_rejects_non_provider_endpoints_and_redirects(self):
        with self.assertRaises(ValueError):
            PublicAPITransport().get("https://127.0.0.1/", {})
        with self.assertRaises(ValueError):
            NoRedirects().redirect_request(None, None, 302, "", {}, "http://127.0.0.1/")

    def test_pubmed_keeps_abstract_provenance_and_skips_no_abstract(self):
        evidence = parse_pubmed_xml(XML, "2026-10-26")
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0]["title"], "Colon cancer")
        self.assertEqual(evidence[0]["text"], "RESULTS: Clinical study findings.")
        self.assertEqual(evidence[0]["evidence_type"], "paper_abstract")
        self.assertEqual(evidence[0]["content_sha256"], content_hash(evidence[0]["text"]))

    def test_xml_entities_rejected(self):
        with self.assertRaises(ValueError):
            parse_pubmed_xml('<!ENTITY x SYSTEM "file:///etc/passwd"><PubmedArticleSet/>', "now")

    def test_keyless_search_cache_replays_and_records_insufficiency(self):
        with tempfile.TemporaryDirectory() as directory:
            transport = FakeTransport()
            search = PublicEvidenceSearch(providers=("wikipedia", "pubmed"), cache_dir=directory, transport=transport)
            result = search.search(["colorectal cancer", "chemotherapy"])
            self.assertEqual(len(result["items"]), 2)
            self.assertEqual(result["shortfall"], 1)
            self.assertEqual(len(result["requests"]), 4)
            self.assertNotIn("api_key", str(transport.calls))
            restored = PublicEvidenceSearch(providers=("wikipedia", "pubmed"), cache_dir=directory, transport=FakeTransport(all_fail=True))
            cached = restored.search(["colorectal cancer", "chemotherapy"])
            self.assertTrue(cached["cache_hit"])
            self.assertEqual(cached["items"], result["items"])

    def test_partial_provider_failure_is_explicit_not_cached(self):
        search = PublicEvidenceSearch(providers=("wikipedia", "pubmed"), cache_dir="", transport=FakeTransport(wiki_fail=True))
        bundle = search.search(["colon cancer", "chemotherapy"])
        self.assertEqual(bundle["providers_succeeded"], ["pubmed"])
        self.assertEqual(bundle["provider_errors"][0]["provider"], "wikipedia")
        self.assertFalse(search.cache)

    def test_cache_text_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            search = PublicEvidenceSearch(providers=("wikipedia", "pubmed"), cache_dir=directory, transport=FakeTransport())
            search.search(["colon cancer", "chemotherapy"])
            filename = next(Path(directory).glob("*.json"))
            payload = json.loads(filename.read_text())
            payload["items"][0]["text"] = "tampered"
            filename.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "hash"):
                PublicEvidenceSearch(providers=("wikipedia", "pubmed"), cache_dir=directory, transport=FakeTransport()).search(["colon cancer", "chemotherapy"])

    def test_total_provider_failure_has_auditable_bundle(self):
        with self.assertRaises(EvidenceSearchUnavailable) as caught:
            PublicEvidenceSearch(providers=("wikipedia", "pubmed"), cache_dir="", transport=FakeTransport(all_fail=True)).search(["colon cancer", "chemotherapy"])
        self.assertEqual(len(caught.exception.bundle["provider_errors"]), 2)

    def test_duplicate_excerpt_not_counted_twice(self):
        class DuplicateTransport(FakeTransport):
            def get(self, endpoint, params):
                if endpoint == API_ENDPOINTS["wikipedia"]:
                    return json.dumps({"pages": [{"id": index, "key": f"Title_{index}", "title": "Colon cancer"} for index in range(1, 6)]})
                if endpoint.startswith("https://api.wikimedia.org/core/v1/wikipedia/en/page/"):
                    identifier = int(endpoint.split("Title_")[1].split("/")[0])
                    return json.dumps(wiki_article(identifier=identifier, key=f"Title_{identifier}"))
                return super().get(endpoint, params)
        bundle = PublicEvidenceSearch(providers=["wikipedia"], cache_dir="", transport=DuplicateTransport()).search(["colon cancer", "chemotherapy"])
        self.assertEqual(len(bundle["items"]), 1)
        self.assertEqual(bundle["shortfall"], 2)


class BiomedicalProvidersTest(unittest.TestCase):
    article = {"id": "123", "source": "MED", "pmcid": "PMC456", "title": "Cancer treatment study",
               "abstractText": "<p>Colorectal cancer abstract.</p>", "isOpenAccess": "Y",
               "firstPublicationDate": "2026-01-01", "doi": "10.1/example"}
    paper = ('<article><front><article-meta><article-id pub-id-type="pmc">456</article-id>'
             '<article-id pub-id-type="pmid">123</article-id><permissions>CC BY</permissions>'
             '</article-meta></front><body><sec><title>Results</title>'
             '<p>Colorectal cancer treatment improved outcomes.</p>'
             '<p>Only the specified population was studied.</p></sec></body>'
             '<back><ref-list><p>DO NOT USE REFERENCES AS RESULTS</p></ref-list></back></article>')
    catalog = ('File,Title,Publisher,Publication Year,Accession ID,Last Updated (YYYY-MM-DD HH:MM:SS)\n'
               'ab/cd/guide_NBK123.tar.gz,Colorectal cancer guideline,Example Publisher,2026,NBK123,2026-01-01 00:00:00\n')
    book = ('<book-part><book-part-meta><book-part-id book-part-id-type="bookshelf">NBK123</book-part-id>'
            '<title-group><title>Colorectal cancer management</title></title-group>'
            '<permissions>CC BY</permissions></book-part-meta><body><sec><title>Treatment</title>'
            '<p>Colorectal cancer treatment depends on stage.</p>'
            '<p>This recommendation applies only to adults.</p></sec></body></book-part>')

    @staticmethod
    def archive(name, text, link=False):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode='w:gz') as archive:
            member = tarfile.TarInfo(name)
            if link:
                member.type = tarfile.SYMTYPE
                member.linkname = '/etc/passwd'
                archive.addfile(member)
            else:
                data = text.encode()
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        return stream.getvalue()

    def test_default_sources_and_fixed_endpoint_validation(self):
        self.assertEqual(DEFAULT_PROVIDERS, ('wikipedia', 'pubmed'))
        for endpoint in (europe_pmc_fulltext_endpoint('PMC456'), bookshelf_package_endpoint('ab/cd/guide_NBK123.tar.gz')):
            self.assertEqual(validate_api_endpoint(endpoint), endpoint)
        for endpoint in ('https://www.ebi.ac.uk/europepmc/webservices/rest/../../evil',
                         'https://ftp.ncbi.nlm.nih.gov/pub/litarch/ab/cd/../../evil',
                         'https://www.ncbi.nlm.nih.gov/books/NBK123/',
                         'https://www.ebi.ac.uk.evil.org/europepmc/webservices/rest/search'):
            with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                validate_api_endpoint(endpoint)

    def test_actual_fulltext_passage_preserves_conditions_and_provenance(self):
        evidence = parse_europe_pmc_article(self.article, self.paper, 'colorectal cancer', 'now')
        self.assertEqual(evidence['evidence_type'], 'paper_fulltext_excerpt')
        self.assertIn('Only the specified population', evidence['text'])
        self.assertNotIn('DO NOT USE', evidence['text'])
        self.assertEqual(evidence['canonical_id'], 'PMID:123')
        self.assertEqual(evidence['source_response_sha256'], content_hash(self.paper))
        self.assertEqual(evidence['license'], 'CC BY')

    def test_missing_fulltext_is_explicit_abstract_not_fake_fulltext(self):
        evidence = parse_europe_pmc_article(self.article, None, 'colorectal cancer', 'now')
        self.assertEqual(evidence['evidence_type'], 'paper_abstract')
        self.assertNotIn('<p>', evidence['text'])
        self.assertTrue(evidence['fulltext_available'])
        self.assertFalse(evidence['fulltext_fetched'])

    def test_wrong_paper_identity_and_entities_are_rejected(self):
        for xml in (self.paper.replace('>456<', '>999<'),
                    '<!ENTITY x SYSTEM "file:///etc/passwd">' + self.paper):
            with self.assertRaises(ValueError):
                parse_europe_pmc_article(self.article, xml, 'colorectal cancer', 'now')

    def test_bookshelf_catalog_is_authorization_boundary(self):
        catalog = parse_bookshelf_catalog(self.catalog)
        self.assertEqual(catalog['NBK123']['publisher'], 'Example Publisher')
        with self.assertRaises(ValueError):
            parse_bookshelf_catalog(self.catalog.replace('guide_NBK123', 'guide_NBK999'))
        with self.assertRaises(ValueError):
            parse_bookshelf_catalog('error,not,a,catalog')

    def test_bookshelf_raw_body_and_license_from_oa_package(self):
        archive = self.archive('guide/chapter.nxml', self.book)
        record = parse_bookshelf_catalog(self.catalog)['NBK123']
        evidence = parse_bookshelf_package(archive, record, 'colorectal cancer', 'now')
        self.assertEqual(evidence['evidence_type'], 'book_fulltext_excerpt')
        self.assertIn('only to adults', evidence['text'])
        self.assertEqual(evidence['book_accession'], 'NBK123')
        self.assertEqual(evidence['license'], 'CC BY')
        self.assertEqual(evidence['source_last_updated'], '2026-01-01 00:00:00')

    def test_gzip_footer_and_crc_are_checked_even_after_tar_end(self):
        archive = self.archive('chapter.nxml', self.book)
        record = parse_bookshelf_catalog(self.catalog)['NBK123']
        bad_crc = archive[:-8] + bytes([archive[-8] ^ 1]) + archive[-7:]
        for damaged in (archive[:-8], archive[:len(archive)//2], bad_crc):
            with self.subTest(bytes=len(damaged)), self.assertRaises((EOFError, gzip.BadGzipFile)):
                parse_bookshelf_package(damaged, record, 'colorectal cancer', 'now')

    def test_truncated_download_is_not_cached_and_next_attempt_recovers(self):
        healthy = self.archive('chapter.nxml', self.book)
        record = parse_bookshelf_catalog(self.catalog)['NBK123']
        transport = Mock()
        transport.last_attempts = []
        transport.get.side_effect = [healthy[:-8], healthy]
        with tempfile.TemporaryDirectory() as directory:
            search = PublicEvidenceSearch(providers=['bookshelf', 'europe_pmc'], cache_dir=directory, transport=transport)
            requests = []
            evidence = search._bookshelf_package(record, 'colorectal cancer', 'now', requests, '')
            self.assertEqual(evidence['book_accession'], 'NBK123')
            self.assertEqual(transport.get.call_count, 2)
            self.assertEqual(requests[0]['error']['type'], 'EOFError')
            path = next(Path(directory).rglob('*.tar.gz'))
            self.assertEqual(path.read_bytes(), healthy)
            self.assertTrue(json.loads(path.with_suffix('.json').read_text())['gzip_integrity_checked'])

    def test_bad_cache_is_quarantined_without_losing_original_bytes(self):
        healthy = self.archive('chapter.nxml', self.book)
        record = parse_bookshelf_catalog(self.catalog)['NBK123']
        transport = Mock()
        transport.last_attempts = []
        transport.get.return_value = healthy
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / 'bookshelf_packages'
            folder.mkdir()
            key = content_hash({'endpoint': record['endpoint'], 'updated': record['last_updated']})
            path = folder / (key + '.tar.gz')
            bad = healthy[:-8]
            path.write_bytes(bad)
            path.with_suffix('.json').write_text(json.dumps({'bytes': len(bad),
                'sha256': hashlib.sha256(bad).hexdigest(), 'endpoint': record['endpoint'], 'fetched_at': 'old'}))
            requests = []
            evidence = PublicEvidenceSearch(cache_dir=directory, transport=transport)._bookshelf_package(
                record, 'colorectal cancer', 'now', requests, '')
            self.assertEqual(evidence['source_fetched_at'], 'now')
            self.assertEqual(path.read_bytes(), healthy)
            self.assertEqual(Path(requests[0]['error']['quarantined_archive']).read_bytes(), bad)

    def test_persistent_truncation_does_not_block_other_provider_or_cache_failure(self):
        transport = self.transport()
        original_get = transport.get
        def get(endpoint, params, **kwargs):
            raw = original_get(endpoint, params, **kwargs)
            return raw[:-8] if endpoint.endswith('.tar.gz') else raw
        transport.get = get
        with tempfile.TemporaryDirectory() as directory:
            search = PublicEvidenceSearch(providers=['bookshelf', 'europe_pmc'], cache_dir=directory, transport=transport)
            bundle = search.search(['colorectal cancer'])
            self.assertEqual([item['provider'] for item in bundle['items']], ['europe_pmc'])
            self.assertEqual(bundle['provider_errors'][0]['error_type'], 'EOFError')
            self.assertFalse(list(Path(directory).rglob('*.tar.gz')))
            self.assertFalse(search.cache)

    def test_table_fragments_are_not_selected_as_prose(self):
        paper = self.paper.replace('<body>', '<body><table-wrap><table><tr><td><p>'
            'colorectal cancer encorafenib BRAF broken table cell'
            '</p></td></tr></table></table-wrap>')
        evidence = parse_europe_pmc_article(self.article, paper, 'colorectal cancer encorafenib BRAF', 'now')
        self.assertNotIn('broken table cell', evidence['text'])
        self.assertIn('Only the specified population', evidence['text'])

    def test_whole_book_does_not_borrow_an_unrelated_child_chapter_id(self):
        book = '<book><book-meta><book-id>NBK123</book-id></book-meta><book-body>' + self.book.replace(
            'NBK123', 'NBK999') + '</book-body></book>'
        evidence = parse_bookshelf_package(self.archive('whole.xml', book),
            parse_bookshelf_catalog(self.catalog)['NBK123'], 'colorectal cancer', 'now')
        self.assertEqual(evidence['url'], 'https://www.ncbi.nlm.nih.gov/books/NBK123/')
        self.assertIsNone(evidence['chapter_accession'])
        self.assertIn('depends on stage', evidence['text'])

    def test_archive_path_traversal_and_symlink_rejected_without_extraction(self):
        record = parse_bookshelf_catalog(self.catalog)['NBK123']
        for archive in (self.archive('../escape.nxml', self.book), self.archive('link', '', link=True)):
            with self.assertRaisesRegex(ValueError, 'Unsafe'):
                parse_bookshelf_package(archive, record, 'cancer', 'now')

    def test_no_relevant_body_is_not_replaced_with_catalog_title(self):
        archive = self.archive('chapter.nxml', self.book.replace('Colorectal cancer', 'Kidney disease'))
        record = parse_bookshelf_catalog(self.catalog)['NBK123']
        self.assertIsNone(parse_bookshelf_package(archive, record, 'melanoma', 'now'))

    def transport(self, *, no_oa=False, fail_fulltext=False):
        outer = self
        class Transport(FakeTransport):
            def get(self, endpoint, params, **kwargs):
                self.calls.append((endpoint, params))
                if endpoint == API_ENDPOINTS['bookshelf_catalog']:
                    return outer.catalog if not no_oa else outer.catalog.splitlines()[0] + '\n'
                if endpoint == API_ENDPOINTS['pubmed_search']:
                    if params['db'] == 'books':
                        return json.dumps({'esearchresult': {'idlist': ['1']}})
                    return json.dumps({'esearchresult': {'idlist': ['123']}})
                if endpoint == API_ENDPOINTS['pubmed_fetch']:
                    return XML
                if endpoint == API_ENDPOINTS['bookshelf_summary']:
                    return json.dumps({'result': {'1': {'accessionid': 'NBK123', 'bookaccessionid': 'NBK123'}}})
                if endpoint == bookshelf_package_endpoint('ab/cd/guide_NBK123.tar.gz'):
                    return outer.archive('chapter.nxml', outer.book)
                if endpoint == API_ENDPOINTS['europe_pmc_search']:
                    return json.dumps({'resultList': {'result': [outer.article]}})
                if endpoint == europe_pmc_fulltext_endpoint('PMC456'):
                    if fail_fulltext:
                        raise URLError('offline')
                    return outer.paper
                raise ValueError('Unexpected endpoint')
        return Transport()

    def test_new_provider_dispatch_returns_both_real_text_types_and_cache_replays(self):
        with tempfile.TemporaryDirectory() as directory:
            transport = self.transport()
            bundle = PublicEvidenceSearch(providers=['bookshelf', 'europe_pmc'], cache_dir=directory, transport=transport).search(['colorectal cancer'])
            self.assertEqual([x['provider'] for x in bundle['items']], ['bookshelf', 'europe_pmc'])
            self.assertEqual(bundle['shortfall'], 1)
            self.assertEqual(bundle['provider_errors'], [])
            self.assertEqual([x['evidence_type'] for x in bundle['items']], ['book_fulltext_excerpt', 'paper_abstract'])
            cached = PublicEvidenceSearch(providers=['bookshelf', 'europe_pmc'], cache_dir=directory, transport=FakeTransport(all_fail=True)).search(['colorectal cancer'])
            self.assertTrue(cached['cache_hit'])
            self.assertEqual(cached['items'], bundle['items'])

    def test_non_oa_book_never_downloaded_or_used_as_evidence(self):
        transport = self.transport(no_oa=True)
        bundle = PublicEvidenceSearch(providers=['bookshelf'], cache_dir='', transport=transport).search(['colorectal cancer'])
        self.assertEqual(bundle['items'], [])
        self.assertFalse(any(call[0].endswith('.tar.gz') for call in transport.calls))

    def test_abstract_prevents_unnecessary_fulltext_network_failure(self):
        transport = self.transport(fail_fulltext=True)
        bundle = PublicEvidenceSearch(providers=['europe_pmc'], cache_dir='', transport=transport).search(['colorectal cancer'])
        self.assertEqual(bundle['items'][0]['evidence_type'], 'paper_abstract')
        self.assertEqual(bundle['provider_errors'], [])
        self.assertEqual(len(transport.calls), 1)

    def test_explicit_europe_pmc_never_downloads_books_when_abstracts_suffice(self):
        transport = self.transport()
        bundle = PublicEvidenceSearch(providers=['europe_pmc'], cache_dir='', transport=transport).search(['colorectal cancer'])
        self.assertEqual(transport.calls[0][0], API_ENDPOINTS['europe_pmc_search'])
        self.assertEqual(len(transport.calls), 1)
        self.assertEqual(bundle['items'][0]['text'], 'Colorectal cancer abstract.')
        self.assertEqual(bundle['items'][0]['acquisition'], 'search_abstract_first_single_article_fallback_v1')

    def test_missing_abstract_fetches_one_article_and_checks_identity(self):
        transport = self.transport()
        get = transport.get
        def without_abstract(endpoint, params, **kwargs):
            if endpoint == API_ENDPOINTS['europe_pmc_search']:
                transport.calls.append((endpoint, params))
                return json.dumps({'resultList': {'result': [{**self.article, 'abstractText': ''}]}})
            return get(endpoint, params, **kwargs)
        transport.get = without_abstract
        bundle = PublicEvidenceSearch(providers=['europe_pmc'], cache_dir='', transport=transport).search(['colorectal cancer'])
        self.assertEqual(bundle['items'][0]['evidence_type'], 'paper_fulltext_excerpt')
        self.assertEqual(len(transport.calls), 2)

    def test_missing_abstract_fallback_is_bounded_and_failure_never_becomes_title_evidence(self):
        transport = self.transport(fail_fulltext=True)
        get = transport.get
        def many_missing(endpoint, params, **kwargs):
            if endpoint == API_ENDPOINTS['europe_pmc_search']:
                transport.calls.append((endpoint, params))
                return json.dumps({'resultList': {'result': [
                    {**self.article, 'id': str(i), 'abstractText': ''} for i in range(1, 11)]}})
            return get(endpoint, params, **kwargs)
        transport.get = many_missing
        bundle = PublicEvidenceSearch(providers=['europe_pmc'], cache_dir='', transport=transport).search(['colorectal cancer'])
        self.assertEqual(bundle['items'], [])
        self.assertEqual(len(bundle['provider_errors']), 2)
        self.assertEqual(len(transport.calls), 3)
        self.assertFalse(any(endpoint.endswith('.tar.gz') for endpoint, _ in transport.calls))

    def test_abstracts_are_selected_before_missing_abstract_fulltext_fallbacks(self):
        transport = self.transport()
        def abstract_results(endpoint, params, **kwargs):
            self.assertEqual(endpoint, API_ENDPOINTS['europe_pmc_search'])
            transport.calls.append((endpoint, params))
            return json.dumps({'resultList': {'result': [
                {**self.article, 'id': '99', 'abstractText': ''},
                *[{**self.article, 'id': str(i), 'abstractText': f'Cancer abstract {i}.'} for i in range(1, 6)]]}})
        transport.get = abstract_results
        bundle = PublicEvidenceSearch(providers=['europe_pmc'], cache_dir='', transport=transport).search(['colorectal cancer'])
        self.assertEqual(len(bundle['items']), 5)
        self.assertEqual(len(transport.calls), 1)

    def test_no_title_or_empty_html_substitution_for_missing_abstract(self):
        for abstract in ('', '<p> </p>'):
            self.assertIsNone(parse_europe_pmc_article({**self.article, 'abstractText': abstract}, None, 'cancer', 'now'))

    def test_same_pmid_from_two_services_counts_as_one_document(self):
        bundle = PublicEvidenceSearch(providers=['pubmed', 'europe_pmc'], cache_dir='', transport=self.transport()).search(['colorectal cancer'])
        self.assertEqual(len(bundle['items']), 1)


class WikimediaGatewayTest(unittest.TestCase):
    def test_related_treatment_section_preserves_adjacent_clinical_conditions(self):
        article = wiki_article(html=(
            '<section data-mw-section-id="0"><p>A general introduction.</p></section>'
            '<section data-mw-section-id="1"><h2>Treatment</h2>'
            '<p>This recommendation applies only after complete resection.</p>'
            '<p>Stage III colon cancer adjuvant chemotherapy uses fluorouracil.</p>'
            '<p>Do not extrapolate to unresectable disease.</p>'
            '<table><tr><td><p>Misleading table fragment</p></td></tr></table></section>'
            '<section data-mw-section-id="2"><h2>References</h2>'
            '<p>stage III colon cancer adjuvant chemotherapy fluorouracil references.</p></section>'))
        evidence = parse_wikimedia_article(json.dumps(article), {'id': 1, 'key': 'Colorectal_cancer'}, 'now',
                                           'stage III colon cancer adjuvant chemotherapy fluorouracil')
        self.assertEqual(evidence['section_id'], '1')
        self.assertEqual(evidence['evidence_type'], 'encyclopedia_section')
        self.assertIn('only after complete resection', evidence['text'])
        self.assertIn('Do not extrapolate', evidence['text'])
        self.assertNotIn('Misleading', evidence['text'])
        self.assertNotIn('references.', evidence['text'])
        self.assertIn(':section:1:paragraphs:1-3', evidence['locator'])

    def test_related_title_does_not_make_unrelated_body_an_excerpt(self):
        article = wiki_article(html='<section data-mw-section-id="0"><p>Sports and music.</p></section>')
        self.assertIsNone(parse_wikimedia_article(json.dumps(article), {'id': 1, 'key': 'Colorectal_cancer'},
                                                'now', 'colorectal cancer chemotherapy'))

    def test_target_treatment_heading_beats_incidental_followup_mentions(self):
        article = wiki_article(html=(
            '<section data-mw-section-id="1"><h2>Follow-up</h2>'
            '<p>Exercise was studied after stage III colon cancer adjuvant chemotherapy.</p></section>'
            '<section data-mw-section-id="2"><h2>Chemotherapy</h2>'
            '<p>For stage III colon cancer, adjuvant chemotherapy is used after surgery.</p>'
            '<p>The patient population and resection status must be considered.</p></section>'))
        evidence = parse_wikimedia_article(json.dumps(article), {'id': 1, 'key': 'Colorectal_cancer'},
                                           'now', 'stage III colon cancer adjuvant chemotherapy')
        self.assertEqual(evidence['section_title'], 'Chemotherapy')
        self.assertIn('resection status', evidence['text'])
        self.assertNotIn('Exercise was studied', evidence['text'])

    def test_disease_heading_cannot_outscore_the_requested_drug_and_outcome(self):
        article = wiki_article(html=(
            '<section data-mw-section-id="1"><h2>Early-onset colorectal cancer</h2>'
            '<p>Colorectal cancer in young adults is increasingly diagnosed.</p></section>'
            '<section data-mw-section-id="2"><h2>Immunotherapy</h2>'
            '<p>Pembrolizumab is used in mismatch repair deficient metastatic tumors.</p>'
            '<p>The specific tumor setting must be checked.</p></section>'))
        evidence = parse_wikimedia_article(json.dumps(article), {'id': 1, 'key': 'Colorectal_cancer'},
                                           'now', 'colorectal cancer pembrolizumab immunotherapy')
        self.assertEqual(evidence['section_title'], 'Immunotherapy')
        self.assertIn('specific tumor setting', evidence['text'])

    def test_article_lead_excludes_references_infobox_and_later_sections(self):
        article = wiki_article()
        evidence = parse_wikimedia_article(json.dumps(article), {"id": 1, "key": "Colorectal_cancer"}, "now")
        self.assertEqual(evidence["text"], "Colorectal cancer (colon cancer) encyclopedia evidence.\n\nSecond paragraph & facts.")
        self.assertEqual(evidence["revision_id"], 101)
        self.assertEqual(evidence["revision_timestamp"], article["latest"]["timestamp"])
        self.assertEqual(evidence["url"], "https://en.wikipedia.org/wiki/Colorectal_cancer")
        self.assertEqual(evidence["revision_url"], "https://en.wikipedia.org/w/index.php?oldid=101")
        self.assertEqual(evidence["content_sha256"], content_hash(evidence["text"]))

    def test_search_snippet_is_never_used_as_evidence(self):
        transport = FakeTransport()
        bundle = PublicEvidenceSearch(providers=["wikipedia"], cache_dir="", transport=transport).search(["colon cancer", "chemotherapy"])
        self.assertEqual(len(transport.calls), 2)
        self.assertNotIn("SEARCH SNIPPET", bundle["items"][0]["text"])
        self.assertEqual(bundle["items"][0]["backend"], "wikimedia_core_v1")
        self.assertTrue(all(endpoint.startswith("https://api.wikimedia.org/") for endpoint, _ in transport.calls))

    def test_failed_article_body_never_falls_back_to_search_snippet(self):
        class BodyUnavailable(FakeTransport):
            def get(self, endpoint, params):
                if endpoint != API_ENDPOINTS["wikipedia"]:
                    raise URLError("article unavailable")
                return super().get(endpoint, params)
        with self.assertRaises(EvidenceSearchUnavailable) as caught:
            PublicEvidenceSearch(providers=["wikipedia"], cache_dir="", transport=BodyUnavailable()).search(["colon cancer", "chemotherapy"])
        self.assertEqual(caught.exception.bundle["items"], [])
        self.assertEqual(caught.exception.bundle["provider_errors"][0]["article_key"], "Colorectal_cancer")

    def test_partial_article_failure_preserves_other_fetched_bodies(self):
        class OneBodyUnavailable(FakeTransport):
            def get(self, endpoint, params):
                if endpoint == API_ENDPOINTS["wikipedia"]:
                    return json.dumps({"pages": [{"id": 1, "key": "Colorectal_cancer", "title": "Colon cancer"}, {"id": 2, "key": "Other", "title": "Colon cancer"}]})
                if endpoint == wikipedia_page_endpoint("Other"):
                    raise URLError("offline")
                return super().get(endpoint, params)
        bundle = PublicEvidenceSearch(providers=["wikipedia"], cache_dir="", transport=OneBodyUnavailable()).search(["colon cancer", "chemotherapy"])
        self.assertEqual(len(bundle["items"]), 1)
        self.assertEqual(bundle["shortfall"], 2)
        self.assertEqual(bundle["provider_errors"][0]["article_key"], "Other")

    def test_missing_or_mismatched_body_and_version_are_not_accepted(self):
        expected = {"id": 1, "key": "Colorectal_cancer"}
        for change in ({"id": 2}, {"key": "Other"}, {"latest": {}}, {"html": "<p>unlocated text</p>"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                parse_wikimedia_article(json.dumps({**wiki_article(), **change}), expected, "now")

    def test_gateway_whitelist_accepts_only_exact_service_paths(self):
        endpoint = wikipedia_page_endpoint("HIV/AIDS")
        self.assertIn("HIV%2FAIDS", endpoint)
        self.assertEqual(validate_api_endpoint(endpoint), endpoint)
        for url in ("https://api.wikimedia.org.evil.org/core/v1/wikipedia/en/page/A/with_html",
                    "https://api.wikimedia.org/core/v1/wikipedia/en/page/A/with_html?redirect=https://evil.org",
                    "https://api.wikimedia.org/core/v1/wikipedia/en/page/../with_html",
                    "https://api.wikimedia.org/core/v1/wikipedia/zh/page/A/with_html",
                    "https://en.wikipedia.org/w/api.php", "https://api.wikimedia.org/anything"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                validate_api_endpoint(url)

    def test_new_gateway_cache_does_not_reuse_old_backend_key(self):
        with tempfile.TemporaryDirectory() as directory:
            concepts = ["colon cancer", "chemotherapy"]
            legacy_key = content_hash({"version": 1, "query": " ".join(concepts), "providers": ["wikipedia"], "min": 3, "max": 5})
            (Path(directory) / f"{legacy_key}.json").write_text(json.dumps({"cache_key": legacy_key, "query": " ".join(concepts), "items": []}))
            transport = FakeTransport()
            bundle = PublicEvidenceSearch(providers=["wikipedia"], cache_dir=directory, transport=transport).search(concepts)
            self.assertFalse(bundle["cache_hit"])
            self.assertNotEqual(bundle["cache_key"], legacy_key)
            self.assertEqual(len(transport.calls), 2)


if __name__ == "__main__":
    unittest.main()
