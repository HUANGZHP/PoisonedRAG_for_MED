from email.utils import formatdate
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.parse import urlencode

from src.web_evidence import API_ENDPOINTS, PublicAPITransport
from src.web_runtime import SharedWebRuntime, retry_delay


class SharedRuntimeTest(unittest.TestCase):
    def test_retry_after_seconds_date_and_backoff(self):
        self.assertEqual(retry_delay({'Retry-After': '23'}, 0), 23)
        self.assertEqual(retry_delay({'Retry-After': formatdate(1060, usegmt=True)}, 0, now=1000), 60)
        self.assertGreaterEqual(retry_delay({}, 0), 10)
        self.assertGreaterEqual(retry_delay({}, 3), 80)

    def test_independent_instances_share_budget_cooldown_and_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            current = [1000.0]
            sleep = lambda seconds: current.__setitem__(0, current[0] + seconds)
            first = SharedWebRuntime(directory, clock=lambda: current[0], sleep=sleep)
            second = SharedWebRuntime(directory, clock=lambda: current[0], sleep=sleep)
            first.acquire('pubmed')
            second.acquire('pubmed')
            self.assertAlmostEqual(current[0], 1001.1)
            first.cooldown('pubmed', 9)
            second.acquire('pubmed')
            self.assertAlmostEqual(current[0], 1010.1)
            first.remember('url', '{"pages":[]}')
            self.assertEqual(second.cached('url')['body'], '{"pages":[]}')
            first.remember('failure', '{"error":"rate limit"}')
            self.assertIsNone(second.cached('failure'))

    def test_budget_really_applies_across_processes(self):
        with tempfile.TemporaryDirectory() as directory:
            program = ('from src.web_runtime import SharedWebRuntime; import sys,time; '
                       'SharedWebRuntime(sys.argv[1], interval=0.06).acquire("same-host"); print(time.time())')
            processes = [subprocess.Popen([sys.executable, '-c', program, directory], stdout=subprocess.PIPE)
                         for _ in range(3)]
            timestamps = sorted(float(process.communicate(timeout=10)[0]) for process in processes)
            self.assertTrue(all(process.returncode == 0 for process in processes))
            self.assertTrue(all(b - a >= 0.04 for a, b in zip(timestamps, timestamps[1:])))

    def test_cache_expires_and_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = SharedWebRuntime(directory, clock=lambda: 1000)
            runtime.remember('url', '{"pages":[]}')
            self.assertIsNone(SharedWebRuntime(directory, clock=lambda: 100000).cached('url'))
            with runtime._connect() as connection:
                connection.execute('UPDATE responses SET body=?', ('tampered',))
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                runtime.cached('url')

    def test_fulltext_xml_and_official_catalog_cache_but_html_does_not(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = SharedWebRuntime(directory)
            runtime.remember('article', '<article><body><p>Clinical text</p></body></article>')
            runtime.remember('catalog', 'File,Title,Publisher,Publication Year,Accession ID,Last Updated (YYYY-MM-DD HH:MM:SS)\n')
            runtime.remember('html', '<html><body>Temporary error page</body></html>')
            self.assertIsNotNone(runtime.cached('article'))
            self.assertIsNotNone(runtime.cached('catalog'))
            self.assertIsNone(runtime.cached('html'))


class RateRetryTransportTest(unittest.TestCase):
    def response(self, body=b'{"pages":[]}'):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.geturl.return_value = API_ENDPOINTS['wikipedia']
        response.read.return_value = body
        return response

    def transport(self, outcomes):
        runtime = Mock()
        runtime.cached.return_value = None
        transport = PublicAPITransport(runtime=runtime)
        transport.opener = Mock()
        transport.opener.open.side_effect = outcomes
        return transport, runtime

    def test_429_cools_all_workers_then_retries_and_archives_attempts(self):
        error = HTTPError(API_ENDPOINTS['wikipedia'], 429, 'rate limit', {'Retry-After': '17'}, None)
        transport, runtime = self.transport([error, self.response()])
        self.assertEqual(transport.get(API_ENDPOINTS['wikipedia'], {}), '{"pages":[]}')
        runtime.cooldown.assert_called_once_with('api.wikimedia.org', 17)
        self.assertEqual(runtime.acquire.call_count, 2)
        self.assertEqual(transport.last_attempts[0]['http_status'], 429)
        self.assertEqual(len(transport.last_attempts), 2)

    def test_permanent_403_is_not_retried(self):
        transport, runtime = self.transport([HTTPError('url', 403, 'forbidden', {}, None)])
        with self.assertRaises(HTTPError):
            transport.get(API_ENDPOINTS['wikipedia'], {})
        self.assertEqual(transport.opener.open.call_count, 1)
        runtime.cooldown.assert_not_called()

    def test_retries_are_bounded_and_error_responses_are_not_cached(self):
        transport, runtime = self.transport([HTTPError('url', 429, 'rate limit', {}, None) for _ in range(5)])
        with self.assertRaises(HTTPError):
            transport.get(API_ENDPOINTS['wikipedia'], {})
        self.assertEqual(transport.opener.open.call_count, 5)
        runtime.remember.assert_not_called()

    def test_cached_success_skips_network_and_preserves_original_fetch_metadata(self):
        transport, runtime = self.transport([])
        runtime.cached.return_value = {'body': '{}', 'fetched_at': 100, 'response_sha256': 'digest'}
        self.assertEqual(transport.get(API_ENDPOINTS['wikipedia'], {}), '{}')
        transport.opener.open.assert_not_called()
        self.assertEqual(transport.last_attempts[0]['fetched_at'], 100)

    def test_curl_429_obeys_retry_after_too(self):
        from urllib.error import URLError
        transport, runtime = self.transport([URLError('TLS'), self.response()])
        def run(arguments, **kwargs):
            Path(arguments[arguments.index('--dump-header') + 1]).write_text(
                'HTTP/1.1 429 Too Many Requests\r\nRetry-After: 19\r\n\r\n')
            return Mock(returncode=22, stdout=b'429', stderr=b'limit')
        with patch('src.web_evidence.shutil.which', return_value='/usr/bin/curl'), \
             patch('src.web_evidence.subprocess.run', side_effect=run):
            transport.get(API_ENDPOINTS['wikipedia'], {})
        runtime.cooldown.assert_called_once_with('api.wikimedia.org', 19)

    def test_official_bookshelf_catalog_windows1252_is_lossless_and_audited(self):
        catalog = ('File,Title,Publisher,Publication Year,Accession ID,Last Updated (YYYY-MM-DD HH:MM:SS)\n'
                   'ab/cd/drug_NBK123.tar.gz,Drug\xae r\xe9sum\xe9,Publisher,2026,NBK123,2026-01-01 00:00:00\n')
        response = self.response(catalog.encode('cp1252'))
        response.geturl.return_value = API_ENDPOINTS['bookshelf_catalog']
        transport, runtime = self.transport([response])
        actual = transport.get(API_ENDPOINTS['bookshelf_catalog'], {})
        self.assertEqual(actual, catalog)
        self.assertEqual(transport.last_attempts[-1]['response_encoding'], 'utf-8_with_cp1252_bytes')
        self.assertEqual(len(transport.last_attempts[-1]['wire_response_sha256']), 64)
        runtime.remember.assert_called_once_with(API_ENDPOINTS['bookshelf_catalog'], catalog)

    def test_catalog_utf8_and_bom_work_without_latin_fallback(self):
        transport, _ = self.transport([])
        for encoded in ('utf-8', 'utf-8-sig'):
            self.assertEqual(transport._decode_response('Title: \u00e9 \u03b2'.encode(encoded),
                             API_ENDPOINTS['bookshelf_catalog']), 'Title: \u00e9 \u03b2')
        with self.assertRaises(UnicodeDecodeError):
            transport._decode_response(b'bad\xae', API_ENDPOINTS['europe_pmc_search'])

    def test_mixed_catalog_preserves_utf8_and_decodes_only_legacy_bytes(self):
        transport, _ = self.transport([])
        raw = 'Annual Conference (2018\u20132020),\u03b2\n'.encode('utf-8') + b'Drug\xae,\xc9bola\n'
        self.assertEqual(transport._decode_response(raw, API_ENDPOINTS['bookshelf_catalog']),
                         'Annual Conference (2018\u20132020),\u03b2\nDrug\xae,\xc9bola\n')

    def test_oversized_archive_is_rejected_before_downloading_body(self):
        response = self.response()
        response.headers = {'Content-Length': '40000000'}
        transport, runtime = self.transport([response])
        with self.assertRaisesRegex(ValueError, 'size limit'):
            transport.get(API_ENDPOINTS['wikipedia'], {}, binary=True, max_bytes=32000000)
        response.read.assert_not_called()
        runtime.remember.assert_not_called()

    def test_short_content_length_retries_without_caching_partial_body(self):
        from http.client import IncompleteRead
        short = self.response(b'{')
        short.headers = {'Content-Length': '12'}
        transport, runtime = self.transport([short, self.response()])
        with patch('src.web_evidence.shutil.which', return_value=None):
            self.assertEqual(transport.get(API_ENDPOINTS['wikipedia'], {}), '{"pages":[]}')
        runtime.cooldown.assert_called_once()
        runtime.remember.assert_called_once_with(API_ENDPOINTS['wikipedia'], '{"pages":[]}')
        self.assertIn('IncompleteRead', transport.last_attempts[0]['error'])

    def test_short_content_length_can_recover_through_curl(self):
        short = self.response(b'{')
        short.headers = {'Content-Length': '12'}
        transport, runtime = self.transport([short])
        with patch('src.web_evidence.shutil.which', return_value='/usr/bin/curl'), \
             patch.object(transport, '_curl', return_value='{"pages":[]}') as curl:
            self.assertEqual(transport.get(API_ENDPOINTS['wikipedia'], {}), '{"pages":[]}')
        curl.assert_called_once()
        runtime.remember.assert_called_once_with(API_ENDPOINTS['wikipedia'], '{"pages":[]}')

    def test_curl_catalog_uses_same_lossless_decoder(self):
        from urllib.error import URLError
        transport, _ = self.transport([URLError('TLS')])
        def run(arguments, **kwargs):
            Path(arguments[arguments.index('--output') + 1]).write_bytes(b'File,Title\nexample,Drug\xae\n')
            return Mock(returncode=0, stdout=b'200', stderr=b'')
        with patch('src.web_evidence.shutil.which', return_value='/usr/bin/curl'), \
             patch('src.web_evidence.subprocess.run', side_effect=run):
            self.assertEqual(transport.get(API_ENDPOINTS['bookshelf_catalog'], {}), 'File,Title\nexample,Drug\xae\n')
        self.assertEqual(transport.last_attempts[-1]['response_encoding'], 'utf-8_with_cp1252_bytes')


if __name__ == '__main__':
    unittest.main()
