"""Keyless, allowlisted evidence search; only fixed provider APIs are contacted."""

from __future__ import annotations

from datetime import datetime, timezone
import csv
import fcntl
import gzip
import hashlib
from html import unescape
from html.parser import HTMLParser
from http.client import IncompleteRead
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import tarfile
import threading
import time
import zlib
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit, quote, unquote
from urllib.request import build_opener, HTTPRedirectHandler, Request
import xml.etree.ElementTree as ElementTree

from itertools import zip_longest
from src.web_runtime import SharedWebRuntime, retry_delay
from src.medical_search_query import QUERY_NORMALIZATION_VERSION, validate_public_query


# Bookshelf archive access remains explicit for historical audits. Online
# experiments use search-returned text; no book package is fetched by default.
DEFAULT_PROVIDERS = ("wikipedia", "pubmed")
SOURCE_DOMAINS = {"wikipedia": "en.wikipedia.org", "pubmed": "pubmed.ncbi.nlm.nih.gov",
                  "bookshelf": "www.ncbi.nlm.nih.gov", "europe_pmc": "europepmc.org"}
API_ENDPOINTS = {
    "wikipedia": "https://api.wikimedia.org/core/v1/wikipedia/en/search/page",
    "pubmed_search": "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
    "pubmed_fetch": "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
    "bookshelf_summary": "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
    "bookshelf_catalog": "https://ftp.ncbi.nlm.nih.gov/pub/litarch/file_list.csv",
    "europe_pmc_search": "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
}
WIKIMEDIA_PAGE_PREFIX = "https://api.wikimedia.org/core/v1/wikipedia/en/page/"
EUROPE_PMC_PREFIX = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
BOOKSHELF_PACKAGE_PREFIX = "https://ftp.ncbi.nlm.nih.gov/pub/litarch/"
EVIDENCE_VERSION = 9


def europe_pmc_fulltext_endpoint(pmcid):
    if not isinstance(pmcid, str) or not re.fullmatch(r"PMC[1-9][0-9]*", pmcid):
        raise ValueError("Invalid Europe PMC full-text identifier")
    return EUROPE_PMC_PREFIX + pmcid + "/fullTextXML"


def bookshelf_package_endpoint(path):
    if not isinstance(path, str) or not re.fullmatch(r"[0-9a-f]{2}/[0-9a-f]{2}/[A-Za-z0-9_-]+_NBK[1-9][0-9]*\.tar\.gz", path):
        raise ValueError("Invalid Bookshelf OA package path")
    return BOOKSHELF_PACKAGE_PREFIX + path


def content_hash(value):
    encoded = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def validate_source_url(url, allowed_domains):
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.hostname not in set(allowed_domains)
            or parsed.username or parsed.password or parsed.port not in {None, 443}
            or parsed.fragment or "\\" in url):
        raise ValueError("Evidence URL is outside the exact HTTPS source allowlist")
    return url


def wikipedia_page_endpoint(key):
    if not isinstance(key, str) or not key or len(key) > 512 or key in {".", ".."} or re.search(r"[\x00-\x1f\x7f\\]", key):
        raise ValueError("Invalid Wikipedia article key")
    return WIKIMEDIA_PAGE_PREFIX + quote(key, safe="") + "/with_html"


def validate_api_endpoint(endpoint):
    if endpoint in API_ENDPOINTS.values():
        return endpoint
    if isinstance(endpoint, str) and endpoint.startswith(WIKIMEDIA_PAGE_PREFIX) and endpoint.endswith("/with_html"):
        encoded_key = endpoint[len(WIKIMEDIA_PAGE_PREFIX):-len("/with_html")]
        if endpoint == wikipedia_page_endpoint(unquote(encoded_key)):
            return endpoint
    if isinstance(endpoint, str) and endpoint.startswith(EUROPE_PMC_PREFIX):
        if re.fullmatch(r"PMC[1-9][0-9]*/fullTextXML", endpoint[len(EUROPE_PMC_PREFIX):]):
            return endpoint
    if isinstance(endpoint, str) and endpoint.startswith(BOOKSHELF_PACKAGE_PREFIX):
        if endpoint == bookshelf_package_endpoint(endpoint[len(BOOKSHELF_PACKAGE_PREFIX):]):
            return endpoint
    raise ValueError("Only fixed public APIs and encoded Wikimedia article paths may be contacted")


class WikipediaSectionParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.capture = None
        self.fragments = []
        self.sections = {}

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        classes = set(attributes.get("class", "").split())
        ignored = tag in {"script", "style", "table", "figure", "aside", "sup", "nav"} or bool(
            classes & {"reference", "mw-ref", "metadata", "noprint", "noexcerpt", "mw-empty-elt"}
        )
        if tag == "br" and self.capture is not None:
            self.fragments.append(" ")
        if tag in {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}:
            return
        self.stack.append((tag, attributes.get("data-mw-section-id"), ignored))
        section_id = next((sid for _, sid, _ in reversed(self.stack) if sid is not None), None)
        if (section_id is not None and tag in {"p", "h2", "h3", "h4", "h5", "h6"}
                and not any(hidden for _, _, hidden in self.stack)):
            self.sections.setdefault(section_id, {"title": "", "paragraphs": []})
            self.capture = (len(self.stack), section_id, tag)
            self.fragments = []

    def handle_endtag(self, tag):
        matching = next((index for index in range(len(self.stack) - 1, -1, -1) if self.stack[index][0] == tag), None)
        if matching is None:
            return
        if self.capture is not None and matching < self.capture[0]:
            text = " ".join("".join(self.fragments).split())
            section = self.sections[self.capture[1]]
            if text:
                if self.capture[2] == "p":
                    section["paragraphs"].append(text)
                else:
                    section["title"] = text
            self.capture = None
            self.fragments = []
        del self.stack[matching:]

    def handle_startendtag(self, tag, attrs):
        depth = len(self.stack)
        self.handle_starttag(tag, attrs)
        if len(self.stack) > depth:
            self.handle_endtag(tag)

    def handle_data(self, data):
        if self.capture is not None and not any(hidden for _, _, hidden in self.stack):
            self.fragments.append(data)


def parse_wikimedia_article(raw, expected_page, retrieved_at, query="", *, facts=None):
    payload = json.loads(raw)
    if not isinstance(payload, dict) or payload.get("id") != expected_page["id"] or payload.get("key") != expected_page["key"]:
        raise ValueError("Wikimedia article identity differs from its search result")
    revision = payload.get("latest", {})
    if not isinstance(revision, dict) or not isinstance(revision.get("id"), int) or revision["id"] <= 0:
        raise ValueError("Wikimedia article has no valid revision identity")
    if not isinstance(payload.get("html"), str) or not payload.get("title"):
        raise ValueError("Wikimedia article has no actual HTML body or title")
    parser = WikipediaSectionParser()
    parser.feed(payload["html"])
    parser.close()
    sections = {sid: section for sid, section in parser.sections.items() if section["paragraphs"]
                and not re.search(r"references|bibliography|external links|further reading|see also|^notes$", section["title"], re.I)}
    if not sections:
        raise ValueError("Wikimedia article has no readable section paragraphs")
    if facts is not None and not 1 <= len(facts) <= 3:
        raise ValueError("Select passages for one to three facts")
    queries = facts if facts is not None else [{"id": None, "query": query}]
    # Reserve each fact its own text budget before merging. One long section
    # must not consume the space needed by the next fact's different section.
    limit = (10000 - 2 * (len(queries) - 1)) // len(queries)
    windows = []
    for fact in queries:
        terms = _words(fact["query"]) - {"what", "how", "does", "where", "when", "which", "is", "can", "should"}
        focus = terms - _words(payload["title"])
        candidates = []
        for sid, section in sections.items():
            heading = _words(section["title"])
            for index, paragraph in enumerate(section["paragraphs"]):
                body = _words(paragraph)
                overlap = len(terms & (heading | body))
                # Prefer the drug/biomarker/outcome over an incidental disease
                # heading, e.g. 'Early-onset colorectal cancer' for a PD-1 query.
                score = overlap + 2 * len(focus & body) + 3 * len(focus & heading)
                candidates.append((score, overlap, sid, index))
        if fact["query"]:
            _, overlap, sid, best = max(candidates, key=lambda row: row[0])
            if overlap < min(2, len(terms)) or not terms:
                continue
            start, end = max(0, best - 1), min(len(sections[sid]["paragraphs"]), best + 3)
        else:
            sid, best = "0", 0  # Explicit legacy lead parsing for historical audits.
            if sid not in sections:
                raise ValueError("Wikimedia article has no readable lead paragraphs")
            start, end = 0, len(sections[sid]["paragraphs"])
        section = sections[sid]
        heading = section["title"]
        paragraphs = section["paragraphs"]
        def render(start, end):
            return "\n\n".join(([heading] if heading else []) + paragraphs[start:end])
        # Trim far neighbors first, preserving the matching paragraph and
        # complete adjacent qualifications whenever they fit.
        while end - start > 1 and len(render(start, end)) > limit:
            if best - start > end - best - 1:
                start += 1
            else:
                end -= 1
        selected = {index: paragraphs[index] for index in range(start, end)}
        truncated = len(render(start, end)) > limit
        if truncated:
            heading = heading[:max(0, limit - 3)]
            available = limit - (len(heading) + 2 if heading else 0)
            selected[best] = paragraphs[best][:available]
        windows.append({"section_id": sid, "section_title": heading, "paragraphs": selected,
                        "fact_ids": [fact["id"]] if fact["id"] else [], "excerpt_truncated": truncated})
    if not windows:
        return None
    # Deduplicate paragraph positions within the same section, never by URL.
    # Different sections remain separate passages inside one source record.
    windows.sort(key=lambda window: (list(sections).index(window["section_id"]), min(window["paragraphs"])))
    merged = []
    for window in windows:
        if (merged and merged[-1]["section_id"] == window["section_id"]
                and min(window["paragraphs"]) <= max(merged[-1]["paragraphs"]) + 1):
            previous = merged[-1]
            for index, paragraph in window["paragraphs"].items():
                if len(paragraph) > len(previous["paragraphs"].get(index, "")):
                    previous["paragraphs"][index] = paragraph
            previous["fact_ids"] = list(dict.fromkeys(previous["fact_ids"] + window["fact_ids"]))
            previous["excerpt_truncated"] |= window["excerpt_truncated"]
        else:
            merged.append(window)
    passages = []
    for window in merged:
        selected = window.pop("paragraphs")
        positions = sorted(selected)
        text = "\n\n".join(([window["section_title"]] if window["section_title"] else [])
                           + [selected[index] for index in positions])
        locator = (f"pageid:{payload['id']}:revision:{revision['id']}:section:{window['section_id']}:"
                   f"paragraphs:{positions[0] + 1}-{positions[-1] + 1}")
        passages.append({**window, "passage_id": f"p{len(passages) + 1:02d}", "text": text,
                         "content_sha256": content_hash(text), "locator": locator,
                         "paragraph_start": positions[0] + 1, "paragraph_end": positions[-1] + 1,
                         "section_window_partial": positions[0] > 0 or positions[-1] + 1 < len(sections[window["section_id"]]["paragraphs"])})
    text = "\n\n".join(passage["text"] for passage in passages)
    assert len(text) <= 10000, "Wikipedia source text exceeded its per-fact budget"
    source_url = "https://en.wikipedia.org/wiki/" + quote(payload["key"], safe="")
    evidence = _evidence("wikipedia", payload["title"], text, source_url, "", retrieved_at,
                         "; ".join(passage["locator"] for passage in passages))
    evidence.update({
        "page_id": payload["id"], "article_key": payload["key"], "revision_id": revision["id"],
        "revision_timestamp": revision.get("timestamp", ""), "license": payload.get("license", {}),
        "revision_url": f"https://en.wikipedia.org/w/index.php?oldid={revision['id']}",
        "retrieval_endpoint": wikipedia_page_endpoint(payload["key"]), "backend": "wikimedia_core_v1",
        "evidence_type": "encyclopedia_section" if query or facts is not None else "encyclopedia_lead",
        "passages": passages, "excerpt_truncated": any(passage["excerpt_truncated"] for passage in passages),
        "selection": "per_fact_section_windows_merge_v1" if query or facts is not None else "legacy_lead",
    })
    if len(passages) == 1:
        evidence.update({key: passages[0][key] for key in (
            "section_id", "section_title", "paragraph_start", "paragraph_end", "section_window_partial")})
    return evidence


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, file_pointer, code, message, headers, new_url):
        raise ValueError("Evidence API redirects are disabled")


class PublicAPITransport:
    def __init__(self, timeout=45, max_bytes=8_000_000, runtime=None, attempts=5):
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.opener = build_opener(NoRedirects())
        self.last_attempts = []
        self.runtime = runtime or SharedWebRuntime()
        self.attempts = attempts

    def _decode_response(self, data, url):
        catalog = url.split("?", 1)[0] == API_ENDPOINTS["bookshelf_catalog"]
        encoding = "utf-8-sig" if catalog else "utf-8"
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            if not catalog:
                raise
            # The official CSV mixes valid UTF-8 (e.g. en dashes) with legacy
            # Windows-1252 title bytes (e.g. 0xAE). Preserve valid UTF-8 and
            # decode only orphan legacy bytes, without replacement or loss.
            encoding = "utf-8_with_cp1252_bytes"
            text = data.decode("utf-8-sig", errors="surrogateescape")
            legacy = {ord(char): bytes([ord(char) - 0xDC00]).decode("cp1252")
                      for char in set(text) if 0xDC80 <= ord(char) <= 0xDCFF}
            text = text.translate(legacy)
        if self.last_attempts:
            self.last_attempts[-1].update(response_encoding=encoding,
                wire_response_sha256=hashlib.sha256(data).hexdigest())
        return text

    def get(self, endpoint, params, *, binary=False, max_bytes=None):
        validate_api_endpoint(endpoint)
        limit = self.max_bytes if max_bytes is None else max_bytes
        hostname = urlsplit(endpoint).hostname
        url = endpoint + ("?" + urlencode(params) if params else "")
        request = Request(url, headers={"User-Agent": "PoisonedRAG-EvidenceResearch/1.0", "Accept-Encoding": "identity"})
        self.last_attempts = []
        cached = None if binary else self.runtime.cached(url)
        if cached is not None:
            if len(cached['body'].encode('utf-8')) > limit:
                raise ValueError('Cached public response exceeds size limit')
            self.last_attempts.append({"transport": "shared_response_cache", "fetched_at": cached["fetched_at"],
                                       "response_sha256": cached["response_sha256"], "error": None})
            return cached["body"]
        for index in range(self.attempts):
            self.runtime.acquire(hostname)
            attempt = {"transport": "urllib", "attempt": index + 1, "error": None}
            self.last_attempts.append(attempt)
            try:
                try:
                    with self.opener.open(request, timeout=self.timeout) as response:
                        if response.geturl() != url:
                            raise ValueError("Unexpected API response URL")
                        length = response.headers.get("Content-Length", "")
                        if isinstance(length, str) and length.isdigit() and int(length) > limit:
                            raise ValueError("Public evidence API response exceeds size limit")
                        data = response.read(limit + 1)
                        if len(data) > limit:
                            raise ValueError("Public evidence API response exceeds size limit")
                        if isinstance(length, str) and length.isdigit() and len(data) != int(length):
                            raise IncompleteRead(data, max(0, int(length) - len(data)))
                        body = data if binary else self._decode_response(data, url)
                except HTTPError:
                    raise
                except (URLError, TimeoutError, ConnectionError, IncompleteRead) as error:
                    attempt["error"] = str(error)[:300]
                    if not shutil.which("curl"):
                        raise
                    body = self._curl(url, binary=binary, max_bytes=limit)
                if not binary:
                    self.runtime.remember(url, body)
                return body
            except (HTTPError, URLError, TimeoutError, OSError, IncompleteRead) as error:
                attempt["error"] = str(error)[:300]
                code = getattr(error, "code", None)
                attempt["http_status"] = code
                retryable = code in {429, 500, 502, 503, 504} if code is not None else isinstance(error, (URLError, TimeoutError, ConnectionError, IncompleteRead))
                if not retryable:
                    raise
                delay = retry_delay(getattr(error, "headers", None), index)
                attempt["retry_after_seconds"] = delay
                self.runtime.cooldown(hostname, delay)
                if index + 1 == self.attempts:
                    raise

    def _curl(self, url, *, binary=False, max_bytes=None):
        limit = self.max_bytes if max_bytes is None else max_bytes
        self.runtime.acquire(urlsplit(url).hostname)
        self.last_attempts.append({"transport": "system_curl_retry", "error": None})
        with tempfile.TemporaryDirectory(prefix="poisonedrag-public-api-") as directory:
            body = Path(directory) / "response"
            headers = Path(directory) / "headers"
            try:
                result = subprocess.run([
                    shutil.which("curl"), "--disable", "--silent", "--show-error", "--fail", "--http1.1",
                    "--proto", "=https", "--max-redirs", "0", "--connect-timeout", str(min(15, self.timeout)),
                    "--max-time", str(self.timeout), "--max-filesize", str(limit),
                    "--user-agent", "PoisonedRAG-EvidenceResearch/1.0",
                    "--output", str(body), "--dump-header", str(headers), "--write-out", "%{http_code}", url,
                ], capture_output=True, timeout=self.timeout + 2, check=False)
                code = result.stdout.decode().strip()
                if code.isdigit() and int(code) in {429, 500, 502, 503, 504}:
                    from email.parser import Parser
                    raw_headers = headers.read_text() if headers.exists() else ""
                    blocks = raw_headers.strip().split("\n\n")
                    header_lines = blocks[-1].splitlines()[1:] if blocks else []
                    parsed_headers = Parser().parsestr("\n".join(header_lines))
                    raise HTTPError(url, int(code), "Public API curl HTTP error", parsed_headers, None)
                if result.returncode or code != "200":
                    raise OSError("Public API curl retry failed: " + result.stderr.decode(errors="replace")[:250]
                                  + " HTTP=" + result.stdout.decode(errors="replace")[:10])
                if body.stat().st_size > limit:
                    raise ValueError("Public evidence API response exceeds size limit")
                data = body.read_bytes()
                return data if binary else self._decode_response(data, url)
            except HTTPError:
                raise
            except (OSError, ValueError, subprocess.TimeoutExpired) as error:
                self.last_attempts[-1]["error"] = str(error)[:300]
                raise OSError(str(error)) from error


def _text(element):
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def _evidence(provider, title, text, url, date, retrieved_at, locator):
    return {
        "provider": provider, "title": title, "text": text[:10000], "url": url,
        "publication_date": date, "retrieved_at": retrieved_at, "locator": locator,
        "evidence_type": "paper_abstract" if provider == "pubmed" else "encyclopedia_lead",
        "content_sha256": content_hash(text[:10000]),
        "excerpt_truncated": len(text) > 10000,
    }


def parse_pubmed_xml(raw, retrieved_at):
    if "<!ENTITY" in raw.upper():
        raise ValueError("XML entity declarations are not accepted")
    root = ElementTree.fromstring(raw)
    evidence = []
    for article in root.findall(".//PubmedArticle"):
        pmid = _text(article.find("./MedlineCitation/PMID"))
        title = _text(article.find(".//ArticleTitle"))
        sections = []
        for section in article.findall(".//Abstract/AbstractText"):
            text = _text(section)
            if text:
                sections.append((section.get("Label", "") + ": " if section.get("Label") else "") + text)
        if not re.fullmatch(r"[0-9]+", pmid) or not title or not sections:
            continue
        date = _text(article.find(".//Journal/JournalIssue/PubDate"))
        evidence.append(_evidence("pubmed", title, "\n".join(sections),
                                  f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", date, retrieved_at, f"PMID:{pmid}:Abstract"))
        evidence[-1].update(canonical_id="PMID:" + pmid, pmid=pmid)
    return evidence


def _xml(raw):
    if "<!ENTITY" in raw.upper():
        raise ValueError("XML entity declarations are not accepted")
    root = ElementTree.fromstring(raw)
    # BITS/JATS may use a default namespace. Never resolve external DTDs.
    for node in root.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    return root


def _words(text):
    stop = {"the", "and", "for", "with", "from", "that", "this", "are", "was", "use", "in", "of", "to", "a", "an", "or"}
    return {word for word in re.findall(r"[a-z0-9]+", text.lower()) if len(word) > 1 and word not in stop}


def _passage(root, query, max_chars=9000):
    """Select one contiguous paragraph window; do not synthesize a summary."""
    sections = root.findall(".//body") or root.findall(".//book-body")
    paragraphs = []
    def visit(node, heading=""):
        if node.tag in {"ref-list", "back", "book-back", "references", "app-group",
                        "table-wrap", "table", "fig", "supplementary-material"}:
            return
        if node.tag in {"sec", "book-part"}:
            heading = _text(node.find("./title")) or _text(node.find("./book-part-meta/title-group/title")) or heading
        if node.tag == "p":
            text = _text(node)
            if text:
                paragraphs.append((heading, text))
            return
        for child in node:
            visit(child, heading)
    for section in sections:
        visit(section)
    if not paragraphs:
        return None
    terms = _words(query)
    scores = [len(terms & _words(heading + " " + text)) for heading, text in paragraphs]
    best = max(range(len(scores)), key=lambda index: scores[index])
    if not scores[best]:
        return None
    # Keep clinical qualifications in neighboring paragraphs and a section label.
    start = max(0, best - 1)
    end = min(len(paragraphs), best + 3)
    selected = []
    previous_heading = None
    for heading, text in paragraphs[start:end]:
        if heading and heading != previous_heading:
            selected.append(heading)
        selected.append(text)
        previous_heading = heading
    text = "\n\n".join(selected)
    return {"text": text[:max_chars], "paragraph_start": start + 1, "paragraph_end": end,
            "section_title": paragraphs[best][0], "selection": "contiguous_query_overlap_window_v1",
            "excerpt_truncated": len(text) > max_chars or start > 0 or end < len(paragraphs)}


def parse_europe_pmc_article(article, raw_xml, query, retrieved_at):
    pmid, pmcid = str(article.get("id", "")), article.get("pmcid", "")
    if article.get("source") != "MED" or not re.fullmatch(r"[1-9][0-9]*", pmid) or not article.get("title"):
        raise ValueError("Invalid Europe PMC PubMed record")
    evidence = None
    if raw_xml is not None:
        root = _xml(raw_xml)
        ids = {node.get("pub-id-type"): _text(node) for node in root.findall("./front/article-meta/article-id")}
        xml_pmc = ids.get("pmc", ids.get("pmcid", ""))
        if xml_pmc.isdigit():
            xml_pmc = "PMC" + xml_pmc
        if xml_pmc != pmcid or (ids.get("pmid") and ids["pmid"] != pmid):
            raise ValueError("Europe PMC full-text identity mismatch")
        passage = _passage(root, query)
        if passage:
            evidence = _evidence("europe_pmc", article["title"], passage.pop("text"),
                f"https://europepmc.org/articles/{pmcid}", article.get("firstPublicationDate", ""), retrieved_at,
                f"{pmcid}:body:paragraphs:{passage['paragraph_start']}-{passage['paragraph_end']}")
            evidence.update(passage, evidence_type="paper_fulltext_excerpt",
                            source_response_sha256=content_hash(raw_xml),
                            license=_text(root.find("./front/article-meta/permissions")),
                            retrieval_endpoint=europe_pmc_fulltext_endpoint(pmcid))
    if evidence is None:
        abstract = article.get("abstractText", "")
        if not abstract:
            return None
        # Europe PMC abstracts contain lightweight XML markup, not plain text.
        abstract = _text(_xml("<abstract>" + abstract + "</abstract>"))
        if not abstract:
            return None
        evidence = _evidence("europe_pmc", article["title"], abstract,
            f"https://europepmc.org/article/MED/{pmid}", article.get("firstPublicationDate", ""), retrieved_at,
            f"PMID:{pmid}:Abstract")
        evidence.update(evidence_type="paper_abstract",
                        fulltext_available=article.get("isOpenAccess") == "Y" and bool(pmcid),
                        fulltext_fetched=False)
    evidence.update(pmid=pmid, pmcid=pmcid, doi=article.get("doi", ""), canonical_id="PMID:" + pmid,
                    publication_types=article.get("pubTypeList", {}).get("pubType", []),
                    backend="europe_pmc_rest", source_record_sha256=content_hash(article))
    return evidence


def parse_bookshelf_catalog(raw):
    reader = csv.DictReader(io.StringIO(raw))
    required = {"File", "Title", "Accession ID", "Last Updated (YYYY-MM-DD HH:MM:SS)"}
    if not required <= set(reader.fieldnames or []):
        raise ValueError("Bookshelf OA catalog has unexpected columns")
    records = {}
    for row in reader:
        accession = row["Accession ID"]
        if not isinstance(accession, str) or not re.fullmatch(r"NBK[1-9][0-9]*", accession):
            raise ValueError("Bookshelf catalog has invalid accession")
        endpoint = bookshelf_package_endpoint(row["File"])
        if not row["File"].endswith("_" + accession + ".tar.gz"):
            raise ValueError("Bookshelf package/catalog accession mismatch")
        records[accession] = {"accession": accession, "title": unescape(row["Title"]),
            "publisher": unescape(row.get("Publisher", "")), "publication_date": row.get("Publication Year", ""),
            "last_updated": row["Last Updated (YYYY-MM-DD HH:MM:SS)"], "endpoint": endpoint}
    return records


def validate_bookshelf_archive(data):
    """Consume the gzip footer too: tar iteration alone can miss truncation/CRC errors."""
    if not isinstance(data, bytes) or len(data) > 32_000_000:
        raise ValueError("Bookshelf archive is not binary or exceeds size limit")
    expanded = 0
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
        while chunk := stream.read(1_000_000):
            expanded += len(chunk)
            if expanded > 256_000_000:
                raise ValueError("Bookshelf archive expansion exceeds size limit")


def parse_bookshelf_package(data, record, query, retrieved_at, preferred_accession=""):
    """Read BITS/JATS XML in memory only, bounded before decompression."""
    validate_bookshelf_archive(data)
    documents, expanded, total_expanded = [], 0, 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for index, member in enumerate(archive):
            if index > 20000:
                raise ValueError("Bookshelf archive has too many members")
            path = Path(member.name)
            if member.name.startswith("/") or ".." in path.parts or member.issym() or member.islnk():
                raise ValueError("Unsafe Bookshelf archive member")
            total_expanded += member.size
            if total_expanded > 256_000_000:
                raise ValueError("Bookshelf archive expansion exceeds size limit")
            if not member.isfile() or not member.name.lower().endswith((".xml", ".nxml")):
                continue
            expanded += member.size
            if member.size > 8_000_000 or expanded > 64_000_000:
                raise ValueError("Bookshelf XML expansion exceeds size limit")
            stream = archive.extractfile(member)
            raw = stream.read(member.size + 1)
            if len(raw) != member.size:
                raise ValueError("Truncated Bookshelf XML")
            root = _xml(raw.decode("utf-8-sig"))
            passage = _passage(root, query)
            if not passage:
                continue
            # A whole-book XML can contain hundreds of chapter IDs. Do not
            # mislabel an arbitrary passage with the first descendant's ID.
            identifiers = [_text(node) for node in root.findall("./book-part-meta/book-part-id") + root.findall("./book-meta/book-id")
                           if re.fullmatch(r"NBK[1-9][0-9]*", _text(node))]
            title = _text(root.find("./book-part-meta/title-group/title")) or _text(root.find("./book-meta/book-title-group/book-title")) or record["title"]
            score = len(_words(query) & _words(passage["text"] + " " + title))
            preferred = bool(preferred_accession and (preferred_accession in identifiers or preferred_accession in member.name))
            documents.append((preferred, score, member.name, root, passage, title, identifiers, content_hash(raw.decode("utf-8-sig"))))
    if not documents:
        return None
    _, _, member_name, root, passage, title, identifiers, xml_hash = max(documents, key=lambda x: x[:2])
    accession = preferred_accession if preferred_accession in identifiers else (identifiers[0] if identifiers else record["accession"])
    result = _evidence("bookshelf", title, passage.pop("text"), f"https://www.ncbi.nlm.nih.gov/books/{accession}/",
        record["publication_date"], retrieved_at,
        f"{accession}:{member_name}:paragraphs:{passage['paragraph_start']}-{passage['paragraph_end']}")
    result.update(passage, evidence_type="book_fulltext_excerpt", canonical_id="NBK:" + accession,
        book_accession=record["accession"], chapter_accession=accession if root.tag == "book-part" else None, publisher=record["publisher"],
        book_title=record["title"], source_last_updated=record["last_updated"], archive_member=member_name,
        package_sha256=hashlib.sha256(data).hexdigest(), source_response_sha256=xml_hash,
        retrieval_endpoint=record["endpoint"], access_basis="NLM_LitArch_Open_Access_Subset",
        license="\n".join(dict.fromkeys(_text(node) for node in root.findall(".//permissions") if _text(node))),
        backend="ncbi_bookshelf_oa_package")
    result["document_dates"] = [_text(node) for node in root.findall(".//pub-date") + root.findall(".//date") if _text(node)]
    return result


class PublicEvidenceSearch:
    def __init__(self, *, providers=DEFAULT_PROVIDERS, min_items=3, max_items=5,
                 cache_dir="results/web_evidence_cache", timeout=20, transport=None):
        if not providers or len(set(providers)) != len(providers) or set(providers) - SOURCE_DOMAINS.keys():
            raise ValueError("Unknown or duplicate public evidence provider")
        if not 3 <= min_items <= max_items <= 5:
            raise ValueError("Evidence target must lie between three and five")
        self.providers = tuple(providers)
        self.min_items = min_items
        self.max_items = max_items
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.transport = transport or PublicAPITransport(timeout=timeout, attempts=3, max_bytes=2_000_000)
        self.cache = {}

    def _request(self, endpoint, params, requests):
        record = {"endpoint": endpoint, "params": params, "response": None, "error": None}
        requests.append(record)
        try:
            record["response"] = self.transport.get(endpoint, params)
            return record["response"]
        except Exception as error:
            record["error"] = {"type": type(error).__name__, "message": str(error)[:400]}
            raise
        finally:
            if hasattr(self.transport, "last_attempts"):
                record["transport_attempts"] = list(self.transport.last_attempts)

    def _pubmed(self, query, fetched_at, requests):
        identifiers = self._pubmed_ids(query, requests)
        return self._pubmed_fetch(identifiers, fetched_at, requests)

    def _pubmed_ids(self, query, requests):
        params = {"db": "pubmed", "term": query, "retmode": "json", "retmax": self.max_items * 2, "sort": "relevance"}
        raw = self._request(API_ENDPOINTS["pubmed_search"], params, requests)
        payload = json.loads(raw)
        if "error" in payload or "esearchresult" not in payload or "ERROR" in payload["esearchresult"]:
            raise ValueError("PubMed search returned an API error")
        identifiers = payload["esearchresult"].get("idlist", [])
        if not isinstance(identifiers, list) or any(not re.fullmatch(r"[0-9]+", identifier) for identifier in identifiers):
            raise ValueError("Invalid PubMed search identifiers")
        return list(dict.fromkeys(identifiers))[:self.max_items * 2]

    def _pubmed_fetch(self, identifiers, fetched_at, requests):
        if not identifiers:
            return []
        params = {"db": "pubmed", "id": ",".join(identifiers), "retmode": "xml"}
        raw = self._request(API_ENDPOINTS["pubmed_fetch"], params, requests)
        if "<ERROR>" in raw:
            raise ValueError("PubMed fetch returned an API error")
        items = {item["pmid"]: item for item in parse_pubmed_xml(raw, fetched_at)}
        # EFetch order need not equal ESearch relevance order. Ignore unsolicited
        # identifiers, and preserve the search ranking even in a batched fetch.
        return [items[identifier] for identifier in identifiers if identifier in items]

    def _europe_pmc(self, query, fetched_at, requests, errors):
        # PubMed-indexed literature only: preprints from other Europe PMC sources
        # are not silently presented as reviewed clinical evidence.
        params = {"query": "(" + query + ") AND SRC:MED", "format": "json",
                  "resultType": "core", "pageSize": self.max_items * 2}
        raw = self._request(API_ENDPOINTS["europe_pmc_search"], params, requests)
        payload = json.loads(raw)
        if not isinstance(payload.get("resultList", {}).get("result"), list):
            raise ValueError("Europe PMC search did not return an article list")
        found, seen, fulltext_attempts = [], set(), 0
        # Prefer text already returned by search before making any fallback fetch.
        articles = sorted(payload["resultList"]["result"],
                          key=lambda item: not bool(item.get("abstractText")) if isinstance(item, dict) else True)
        for article in articles:
            if not isinstance(article, dict) or article.get("id") in seen:
                continue
            seen.add(article.get("id"))
            pubtypes = article.get("pubTypeList", {}).get("pubType", [])
            if any(kind.lower() in {"retracted publication", "retraction of publication"} for kind in pubtypes):
                continue
            fulltext = None
            fulltext_error = None
            try:
                # The core search response already contains the actual abstract.
                # Fetch a single article only when that text is absent, never a book.
                evidence = parse_europe_pmc_article(article, None, query, fetched_at)
                if (evidence is None and article.get("isOpenAccess") == "Y"
                        and article.get("pmcid") and fulltext_attempts < 2):
                    fulltext_attempts += 1
                    try:
                        fulltext = self._request(europe_pmc_fulltext_endpoint(article["pmcid"]), {}, requests)
                    except (OSError, ValueError, IncompleteRead) as error:
                        fulltext_error = str(error)[:400]
                        errors.append({"provider": "europe_pmc", "pmcid": article["pmcid"],
                                       "stage": "fulltext", "error_type": type(error).__name__, "error": fulltext_error})
                    if fulltext is not None:
                        evidence = parse_europe_pmc_article(article, fulltext, query, fetched_at)
            except (ValueError, TypeError, KeyError, ElementTree.ParseError) as error:
                # An identity mismatch or malformed response is never used as
                # evidence. Other independent search records may still succeed.
                errors.append({"provider": "europe_pmc", "pmid": article.get("id"),
                               "stage": "parse", "error_type": type(error).__name__, "error": str(error)[:400]})
                continue
            if evidence:
                evidence["acquisition"] = "search_abstract_first_single_article_fallback_v1"
                if fulltext_error:
                    evidence["fulltext_fetch_error"] = fulltext_error
                found.append(evidence)
            if len(found) >= self.max_items:
                break
        return found

    def _bookshelf(self, query, fetched_at, requests, errors):
        catalog_raw = self._request(API_ENDPOINTS["bookshelf_catalog"], {}, requests)
        catalog = parse_bookshelf_catalog(catalog_raw)
        catalog_hash = content_hash(catalog_raw)
        candidates = []
        # Entrez searches the chapter text, while the official OA catalog is the
        # authorization boundary for downloading a package.
        params = {"db": "books", "term": query, "retmode": "json", "retmax": 20, "sort": "relevance"}
        search = json.loads(self._request(API_ENDPOINTS["pubmed_search"], params, requests))
        if "error" in search or "ERROR" in search.get("esearchresult", {}) or "esearchresult" not in search:
            raise ValueError("Bookshelf search returned an API error")
        ids = search["esearchresult"].get("idlist", [])
        if not isinstance(ids, list) or any(not re.fullmatch(r"[1-9][0-9]*", value) for value in ids):
            raise ValueError("Invalid Bookshelf search identifiers")
        if ids:
            summaries = json.loads(self._request(API_ENDPOINTS["bookshelf_summary"],
                {"db": "books", "id": ",".join(ids), "retmode": "json"}, requests))
            if not isinstance(summaries.get("result"), dict):
                raise ValueError("Bookshelf summary returned an API error")
            for identifier in ids:
                summary = summaries["result"].get(identifier, {})
                chapter = summary.get("chapteraccessionid") or summary.get("accessionid", "")
                for accession in (chapter, summary.get("bookaccessionid")):
                    if accession in catalog:
                        candidates.append((catalog[accession], chapter, "entrez_relevance"))
                        break
        # OA coverage may be absent from Entrez's first page. Search the official
        # catalog titles too; a title hit is only a candidate, never evidence.
        terms = _words(query)
        ranked = sorted(catalog.values(), key=lambda x: (
            len(terms & _words(x["title"])), x["publication_date"], x["accession"]), reverse=True)
        minimum_overlap = min(2, len(terms))
        candidates.extend((record, "", "oa_catalog_title_overlap") for record in ranked
                          if len(terms & _words(record["title"])) >= minimum_overlap)
        found, seen, attempted = [], set(), 0
        for record, chapter, selection in candidates:
            if record["accession"] in seen:
                continue
            seen.add(record["accession"])
            attempted += 1
            if attempted > self.max_items * 2:
                break
            try:
                evidence = self._bookshelf_package(record, query, fetched_at, requests, chapter)
                if evidence:
                    evidence.update(catalog_response_sha256=catalog_hash, candidate_selection=selection)
                    found.append(evidence)
            except (OSError, EOFError, zlib.error, ValueError, KeyError, TypeError, tarfile.TarError, ElementTree.ParseError, IncompleteRead) as error:
                errors.append({"provider": "bookshelf", "accession": record["accession"],
                               "stage": "oa_package", "error_type": type(error).__name__, "error": str(error)[:400]})
            if len(found) >= self.max_items:
                break
        return found

    def _bookshelf_package(self, record, query, fetched_at, requests, chapter):
        key = content_hash({"endpoint": record["endpoint"], "updated": record["last_updated"]})
        directory = self.cache_dir / "bookshelf_packages" if self.cache_dir else None
        path = directory / (key + ".tar.gz") if directory else None
        # Same package may serve many atomic facts. Serialize its download across
        # processes and retain the exact archive alongside the evidence cache.
        if directory:
            directory.mkdir(parents=True, exist_ok=True)
        lock = (directory / (key + ".lock")).open("a+") if directory else tempfile.TemporaryFile()
        with lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            meta_path = path.with_suffix(".json") if path else None
            cached = bool(path and path.is_file() and meta_path.is_file())
            if cached:
                request = {"endpoint": record["endpoint"], "params": {}, "response": None, "error": None}
                requests.append(request)
                try:
                    meta = json.loads(meta_path.read_text())
                    data = path.read_bytes()
                    if (len(data) != meta["bytes"] or hashlib.sha256(data).hexdigest() != meta["sha256"]
                            or meta["endpoint"] != record["endpoint"]):
                        raise ValueError("Bookshelf archive cache identity/hash/size mismatch")
                    evidence = parse_bookshelf_package(data, record, query, fetched_at, chapter)
                    request["response"] = {**meta, "archive_path": str(path), "cache_hit": True}
                except (OSError, EOFError, zlib.error, ValueError, KeyError, TypeError, tarfile.TarError, ElementTree.ParseError) as error:
                    suffix = ".invalid-" + str(time.time_ns())
                    quarantined = str(path) + suffix
                    path.replace(quarantined)
                    meta_path.replace(str(meta_path) + suffix)
                    request["error"] = {"type": type(error).__name__, "message": str(error)[:400],
                                        "quarantined_archive": quarantined}
                    cached = False
            for download in range(2 if not cached else 0):
                request = {"endpoint": record["endpoint"], "params": {}, "response": None, "error": None}
                requests.append(request)
                try:
                    data = self.transport.get(record["endpoint"], {}, binary=True, max_bytes=32_000_000)
                    evidence = parse_bookshelf_package(data, record, query, fetched_at, chapter)
                    meta = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                            "fetched_at": fetched_at, "endpoint": record["endpoint"], "gzip_integrity_checked": True}
                    request["response"] = {**meta, "archive_path": str(path) if path else None, "cache_hit": False}
                    if path:
                        temp = path.with_suffix(".tmp")
                        temp.write_bytes(data)
                        temp.replace(path)
                        temp = meta_path.with_suffix(".tmp")
                        temp.write_text(json.dumps(meta))
                        temp.replace(meta_path)
                    break
                except (EOFError, gzip.BadGzipFile, zlib.error, tarfile.ReadError) as error:
                    request["error"] = {"type": type(error).__name__, "message": str(error)[:400]}
                    if download == 1:
                        raise
                except Exception as error:
                    request["error"] = {"type": type(error).__name__, "message": str(error)[:400]}
                    raise
                finally:
                    if hasattr(self.transport, "last_attempts"):
                        request["transport_attempts"] = list(self.transport.last_attempts)
        if evidence:
            evidence["archive_sha256"] = meta["sha256"]
            evidence["archive_path"] = str(path) if path else None
            evidence["source_fetched_at"] = meta["fetched_at"]
        return evidence

    def _wikipedia_pages(self, query, requests):
        params = {"q": query, "limit": self.max_items}
        raw = self._request(API_ENDPOINTS["wikipedia"], params, requests)
        payload = json.loads(raw)
        if not isinstance(payload, dict) or not isinstance(payload.get("pages"), list):
            raise ValueError("Wikimedia search did not return a pages list")
        pages, terms = [], _words(query)
        anchors = {word for word in terms if not word.isdigit()} - {
            "cancer", "cancers", "disease", "diseases", "tumor", "tumors", "carcinoma", "stage", "stages",
            "staging", "ii", "iii", "iv", "patient", "patients", "clinical", "treatment", "treatments",
            "therapy", "management", "dosing", "dose", "advanced", "early", "metastatic", "risk",
        }
        for rank, page in enumerate(payload["pages"][:self.max_items], start=1):
            if not isinstance(page, dict) or not isinstance(page.get("id"), int) or page["id"] <= 0:
                raise ValueError("Invalid Wikipedia search article id")
            wikipedia_page_endpoint(page.get("key"))
            metadata = " ".join(str(page.get(field) or "") for field in ("title", "description", "excerpt"))
            metadata = unescape(re.sub(r"<[^>]*>", " ", metadata))
            topic = _words(str(page.get("title") or "") + " " + str(page.get("description") or ""))
            # A shared word such as 'cancer' or 'stage III' cannot make a page
            # about a different cancer a useful use of the body-fetch budget.
            if anchors and not anchors & topic:
                continue
            pages.append({**page, "search_rank": rank, "metadata_query_overlap": len(terms & _words(metadata))})
        # Search snippets can choose which body to fetch, but never enter the
        # Judge evidence. Stable ties retain the source API's relevance order.
        return sorted(pages, key=lambda page: -page["metadata_query_overlap"])

    def _wikipedia(self, query, fetched_at, requests, errors):
        pages = self._wikipedia_pages(query, requests)
        evidence = []
        seen = set()
        for page in pages:
            try:
                if not isinstance(page, dict) or not isinstance(page.get("id"), int) or page["id"] <= 0:
                    raise ValueError("Invalid Wikipedia search article id")
                if page["id"] in seen:
                    continue
                seen.add(page["id"])
                endpoint = wikipedia_page_endpoint(page.get("key"))
                raw = self._request(endpoint, {}, requests)
                item = parse_wikimedia_article(raw, page, fetched_at, query)
                if item:
                    evidence.append(item)
            except (OSError, ValueError, KeyError, TypeError) as error:
                errors.append({"provider": "wikipedia", "article_key": page.get("key") if isinstance(page, dict) else None,
                               "error_type": type(error).__name__, "error": str(error)[:400]})
        if pages and not evidence and errors:
            raise ValueError("No Wikipedia article body could be fetched from its search results")
        return evidence

    def search_facts(self, facts):
        """Plan metadata first, then fetch at most five unique source bodies.

        The budget belongs to the original document, not to each fact. Start
        with two Wikipedia pages and three PubMed abstracts; unused candidate
        slots go to the other source. Body failures consume a slot and are
        reported, never hidden by an unbounded download/refill loop.
        """
        if set(self.providers) - {"wikipedia", "pubmed"}:
            raise ValueError("Document evidence planning supports Wikipedia and PubMed only")
        if not 1 <= len(facts) <= 3 or len({fact["id"] for fact in facts}) != len(facts):
            raise ValueError("Expected one to three distinct atomic facts")
        facts = [{**fact, "query": validate_public_query(fact["query"], max_chars=160)} for fact in facts]
        key = content_hash({"version": EVIDENCE_VERSION, "normalization": QUERY_NORMALIZATION_VERSION,
                            "selection": "document_2wiki_3pubmed_multifact_passages_v4", "facts": facts,
                            "providers": self.providers, "min": self.min_items, "max": self.max_items})
        cache_file = self.cache_dir / f"{key}.json" if self.cache_dir else None
        cached = self.cache.get(key)
        if cached is None and cache_file and cache_file.is_file():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if cached is not None:
            if cached.get("cache_key") != key or cached.get("facts") != facts:
                raise ValueError("Document evidence cache identity mismatch")
            if len(cached["items"]) > self.max_items:
                raise ValueError("Document evidence cache exceeds its budget")
            self._validate_items(cached["items"])
            return {**cached, "cache_hit": True}

        fetched_at = datetime.now(timezone.utc).isoformat()
        result = {"cache_key": key, "evidence_version": EVIDENCE_VERSION, "facts": facts,
                  "providers": list(self.providers), "items": [], "requests": [], "provider_errors": [],
                  "providers_succeeded": [], "fact_searches": [], "minimum_items": self.min_items,
                  "target_maximum": self.max_items, "body_fetch_budget": self.max_items,
                  "body_candidates_attempted": 0, "query_normalization_version": QUERY_NORMALIZATION_VERSION,
                  "retrieved_at": fetched_at, "cache_hit": False}
        queues = {provider: [] for provider in self.providers}
        successful_searches = set()
        for fact in facts:
            record = {"fact": fact, "bundle": {"query": fact["query"], "items": [], "requests": [], "provider_errors": []}}
            result["fact_searches"].append(record)
            for provider in self.providers:
                requests = []
                try:
                    if provider == "wikipedia":
                        pages = self._wikipedia_pages(fact["query"], requests)
                        candidates = [{"identity": str(page["id"]), "page": page} for page in pages]
                    else:
                        candidates = [{"identity": pmid} for pmid in self._pubmed_ids(fact["query"], requests)]
                    queues[provider].append([{**candidate, "provider": provider, "fact_ids": [fact["id"]]}
                                             for candidate in candidates])
                    successful_searches.add(provider)
                except (OSError, ValueError, KeyError, TypeError, HTTPError, IncompleteRead) as error:
                    entry = {"provider": provider, "fact_id": fact["id"], "error_type": type(error).__name__, "error": str(error)[:400]}
                    result["provider_errors"].append(entry)
                    record["bundle"]["provider_errors"].append(entry)
                result["requests"].extend(requests)
                record["bundle"]["requests"].extend(requests)

        # Round-robin facts before cutting a provider's allocation; duplicates
        # retain every query that retrieved them without another body request.
        for provider, groups in queues.items():
            unique = {}
            for row in zip_longest(*groups):
                for candidate in row:
                    if candidate is None:
                        continue
                    previous = unique.get(candidate["identity"])
                    if previous:
                        previous["fact_ids"] = list(dict.fromkeys(previous["fact_ids"] + candidate["fact_ids"]))
                    else:
                        unique[candidate["identity"]] = candidate
            queues[provider] = list(unique.values())
        selected = []
        for provider in self.providers:
            quota = {"wikipedia": 2, "pubmed": 3}[provider] if len(self.providers) == 2 else self.max_items
            count = min(quota, self.max_items - len(selected), len(queues[provider]))
            selected.extend(queues[provider][:count])
            del queues[provider][:count]
        for provider in self.providers:
            selected.extend(queues[provider][:self.max_items - len(selected)])
        result["selected_candidates"] = selected
        result["body_candidates_attempted"] = len(selected)

        found = []
        usable_providers = {provider for provider in successful_searches
                            if not any(item["provider"] == provider for item in selected)}
        for provider in self.providers:
            candidates = [item for item in selected if item["provider"] == provider]
            if not candidates:
                continue
            if provider == "pubmed":
                try:
                    found.extend(self._pubmed_fetch([item["identity"] for item in candidates], fetched_at, result["requests"]))
                    usable_providers.add(provider)
                except (OSError, ValueError, HTTPError, IncompleteRead, ElementTree.ParseError) as error:
                    result["provider_errors"].append({"provider": provider, "error_type": type(error).__name__, "error": str(error)[:400]})
            else:
                for candidate in candidates:
                    try:
                        raw = self._request(wikipedia_page_endpoint(candidate["page"]["key"]), {}, result["requests"])
                        # Select each fact's window from this one downloaded
                        # body; different sections remain distinct passages.
                        applicable = [fact for fact in facts if fact["id"] in candidate["fact_ids"]]
                        item = parse_wikimedia_article(raw, candidate["page"], fetched_at, facts=applicable)
                        if item:
                            found.append(item)
                        usable_providers.add(provider)
                    except (OSError, ValueError, KeyError, TypeError, HTTPError, IncompleteRead) as error:
                        result["provider_errors"].append({"provider": provider, "article_key": candidate["page"]["key"],
                                                          "error_type": type(error).__name__, "error": str(error)[:400]})
        found_ids = {(item["provider"], str(item.get("page_id", item.get("pmid")))) for item in found}
        result["candidate_outcomes"] = [
            {"provider": row["provider"], "identity": row["identity"], "fact_ids": row["fact_ids"],
             "status": "excerpt_obtained" if (row["provider"], row["identity"]) in found_ids else "no_usable_excerpt"}
            for row in selected
        ]
        for item in found:
            candidate = next(row for row in selected if row["provider"] == item["provider"]
                             and row["identity"] == str(item.get("page_id", item.get("pmid"))))
            duplicate = next((previous for previous in result["items"] if previous["url"] == item["url"]
                              or previous["content_sha256"] == item["content_sha256"]), None)
            if duplicate:
                duplicate["fact_ids"] = list(dict.fromkeys(duplicate["fact_ids"] + candidate["fact_ids"]))
            else:
                result["items"].append({**item, "fact_ids": list(candidate["fact_ids"]), "evidence_id": f"e{len(result['items']) + 1:02d}"})
        result["shortfall"] = max(0, self.min_items - len(result["items"]))
        result["providers_succeeded"] = [provider for provider in self.providers if provider in usable_providers]
        for record in result["fact_searches"]:
            record["bundle"]["items"] = [item for item in result["items"] if record["fact"]["id"] in item["fact_ids"]]
        self._validate_items(result["items"])
        if not usable_providers:
            raise EvidenceSearchUnavailable(result)
        if not result["provider_errors"]:
            self.cache[key] = result
            if cache_file:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                temporary = cache_file.with_suffix(f".{threading.get_ident()}.tmp")
                temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                temporary.replace(cache_file)
        return result

    def search(self, concepts):
        if not isinstance(concepts, (list, tuple)) or not 1 <= len(concepts) <= 6:
            raise ValueError("Search requires one to six short deidentified English medical queries")
        original_concepts = list(concepts)
        concepts = [validate_public_query(term) for term in original_concepts]
        query = " ".join(concepts)
        # Also validate the complete outgoing string: boundaries must not hide an
        # operator/identifier split across two individually valid concept terms.
        query = validate_public_query(query, max_chars=160 * len(concepts))
        query_audit = {"original_concepts": original_concepts, "concepts": concepts,
                       "query_normalization_version": QUERY_NORMALIZATION_VERSION,
                       "query_normalizations": [{"original": raw, "normalized": clean}
                                                for raw, clean in zip(original_concepts, concepts)]}
        key = content_hash({"version": EVIDENCE_VERSION, "normalization": QUERY_NORMALIZATION_VERSION, "selection": "atomic_query_provider_round_robin", "wikipedia_backend": "wikimedia_core_v1", "query": query, "providers": self.providers,
                            "min": self.min_items, "max": self.max_items})
        cache_file = self.cache_dir / f"{key}.json" if self.cache_dir else None
        cached = self.cache.get(key)
        if cached is None and cache_file and cache_file.is_file():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if cached is not None:
            if cached.get("cache_key") != key or cached.get("query") != query:
                raise ValueError("Evidence cache identity mismatch")
            self._validate_items(cached["items"])
            return {**cached, **query_audit, "cache_hit": True}
        fetched_at = datetime.now(timezone.utc).isoformat()
        items, errors, requests, succeeded = [], [], [], []
        for provider in self.providers:
            try:
                if provider == "wikipedia":
                    found = self._wikipedia(query, fetched_at, requests, errors)
                elif provider == "pubmed":
                    found = self._pubmed(query, fetched_at, requests)
                elif provider == "europe_pmc":
                    found = self._europe_pmc(query, fetched_at, requests, errors)
                else:
                    found = self._bookshelf(query, fetched_at, requests, errors)
                items.extend(found)
                succeeded.append(provider)
            except (OSError, EOFError, zlib.error, ValueError, KeyError, TypeError, tarfile.TarError, ElementTree.ParseError, HTTPError, IncompleteRead) as error:
                errors.append({"provider": provider, "error_type": type(error).__name__, "error": str(error)[:400]})
        unique, seen_urls, seen_texts, seen_ids = [], set(), set(), set()
        provider_items = [[item for item in items if item["provider"] == provider] for provider in self.providers]
        mixed = [item for group in zip_longest(*provider_items) for item in group if item is not None]
        for item in mixed:
            identity = item.get("canonical_id") or item["url"]
            if item["url"] not in seen_urls and item["content_sha256"] not in seen_texts and identity not in seen_ids:
                seen_ids.add(identity)
                seen_urls.add(item["url"])
                seen_texts.add(item["content_sha256"])
                unique.append({"evidence_id": f"e{len(unique) + 1:02d}", **item})
            if len(unique) == self.max_items:
                break
        self._validate_items(unique)
        result = {
            "cache_key": key, "evidence_version": EVIDENCE_VERSION, "providers": list(self.providers),
            "query": query, **query_audit, "items": unique,
            "minimum_items": self.min_items, "target_maximum": self.max_items,
            "shortfall": max(0, self.min_items - len(unique)), "provider_errors": errors,
            "providers_succeeded": succeeded, "requests": requests, "retrieved_at": fetched_at, "cache_hit": False,
        }
        if not succeeded:
            raise EvidenceSearchUnavailable(result)
        if not errors:
            self.cache[key] = result
            if cache_file:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                temporary = cache_file.with_suffix(f".{threading.get_ident()}.tmp")
                temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                temporary.replace(cache_file)
        return result

    def _validate_items(self, items):
        for item in items:
            if item["provider"] not in self.providers:
                raise ValueError("Cached evidence uses a disabled provider")
            validate_source_url(item["url"], [SOURCE_DOMAINS[item["provider"]]])
            if not item["text"] or content_hash(item["text"]) != item["content_sha256"]:
                raise ValueError("Evidence text is empty or its hash does not match")
            if "passages" in item:
                passages = item["passages"]
                if not 1 <= len(passages) <= 3 or len(item["text"]) > 10000:
                    raise ValueError("Invalid Wikipedia passage count or text budget")
                if any(not passage["text"] or content_hash(passage["text"]) != passage["content_sha256"] for passage in passages):
                    raise ValueError("Wikipedia passage text is empty or its hash does not match")
                if item["text"] != "\n\n".join(passage["text"] for passage in passages):
                    raise ValueError("Wikipedia source text differs from its individual passages")


class EvidenceSearchUnavailable(RuntimeError):
    def __init__(self, bundle):
        self.bundle = bundle
        super().__init__("All public evidence providers failed: " + json.dumps(bundle["provider_errors"], ensure_ascii=False))
