# backend/analysis/external_researcher.py

import html
import http.client
import json
import os
import re
import urllib.parse
from typing import List, Dict, Any, Optional

from ..security.retrieval_guard import retrieval_guard
from ..security.prompt_injection import prompt_injection_detector
from ..security.audit_logger import audit_logger


class ExternalResearcher:
    """
    Performs resilient, domain-agnostic academic external research with authoritative
    metadata verification (Crossref, OpenAlex, arXiv, Semantic Scholar), outbound domain
    allowlisting, and indirect prompt injection sanitization.
    """

    def __init__(self):
        self.external_sources = []
        self.tavily_key = os.getenv("TAVILY_API_KEY", "")
        self.tavily = None
        if self.tavily_key:
            try:
                from tavily import TavilyClient
                self.tavily = TavilyClient(api_key=self.tavily_key)
            except Exception:
                self.tavily = None

        self.academic_keywords = [
            "paper", "study", "research", "journal", "conference", "arxiv", "doi",
            "proceedings", "authors", "abstract", "methodology", "benchmark",
            "algorithm", "dataset", "empirical", "findings", "ieee", "pubmed",
            "springer", "nature", "science", "biorxiv", "medrxiv", "acm", "experiment",
            "sciencedirect", "openalex", "semanticscholar", "peer-reviewed", "citations",
            "evaluation", "framework", "architecture", "literature review", "crossref",
        ]

        self.noise_keywords = [
            "bird", "species", "avian", "robin redbreast", "erithacus", "turdus",
            "batman", "superhero", "comic", "character", "dc comics", "gotham",
            "dealership", "dealer", "dealer management", "dms", "automotive dealer",
            "auto dealer", "car dealer", "sales management", "dealership software",
            "game", "gameplay", "movie", "actor", "actress", "imdb", "fandom", "wiki",
            "celebrity", "recipe", "hotel", "restaurant review", "lyrics", "song", "album",
            "apparel", "fashion", "clothing", "shoe", "store", "shop", "retail",
            "ebay", "amazon product", "merchandise", "trailer", "cast",
        ]

    @staticmethod
    def _clean_text(text: str, max_len: int = 600) -> str:
        clean = prompt_injection_detector.sanitize_untrusted_content(
            (text or "")[:max_len], source_label="external_academic_metadata"
        ).sanitized_text
        return re.sub(r"\s+", " ", clean).strip()

    @staticmethod
    def _fetch_text(url: str, timeout: float = 4.0) -> Optional[str]:
        if not retrieval_guard.validate_external_url(url):
            return None
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme.lower() != "https" or not parsed.netloc:
            return None
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        conn = None
        try:
            conn = http.client.HTTPSConnection(parsed.netloc, timeout=timeout)
            conn.request(
                "GET",
                path,
                headers={"User-Agent": "ScrutinAI-ResearchVerifier/2.0 (mailto:research@scrutinai.local)"},
            )
            resp = conn.getresponse()
            if resp.status >= 400:
                return None
            return resp.read().decode("utf-8", errors="ignore")
        except Exception:
            return None
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    @classmethod
    def _fetch_json(cls, url: str, timeout: float = 4.0) -> Optional[Any]:
        body = cls._fetch_text(url, timeout=timeout)
        if not body:
            return None
        try:
            return json.loads(body)
        except Exception:
            return None

    @classmethod
    def _reconstruct_openalex_abstract(cls, inverted_idx: Optional[Dict[str, List[int]]]) -> str:
        if not isinstance(inverted_idx, dict) or not inverted_idx:
            return ""
        positions: List[tuple] = []
        for word, idxs in inverted_idx.items():
            if isinstance(idxs, list):
                for idx in idxs:
                    positions.append((idx, str(word)))
        if not positions:
            return ""
        positions.sort(key=lambda x: x[0])
        return cls._clean_text(" ".join(w for _, w in positions), max_len=600)

    def _search_crossref(self, query: str, rows: int = 4) -> List[Dict[str, Any]]:
        encoded = urllib.parse.quote(query.strip()[:200])
        url = f"https://api.crossref.org/works?query={encoded}&rows={rows}"
        data = self._fetch_json(url)
        items = ((data or {}).get("message") or {}).get("items") or []
        out: List[Dict[str, Any]] = []
        for item in items:
            titles = item.get("title") or []
            title = self._clean_text(titles[0] if titles else "", max_len=240)
            doi = str(item.get("DOI") or "").strip()
            item_url = str(item.get("URL") or (f"https://doi.org/{doi}" if doi else "")).strip()
            if not title or not item_url or not retrieval_guard.validate_external_url(item_url):
                continue
            authors_raw = item.get("author") or []
            authors = [
                f"{a.get('given', '')} {a.get('family', '')}".strip()
                for a in authors_raw[:6]
                if a.get("family") or a.get("given")
            ]
            date_parts = (((item.get("published-print") or item.get("published-online") or item.get("created") or {}).get("date-parts")) or [[None]])[0]
            year = date_parts[0] if date_parts else None
            venues = item.get("container-title") or []
            venue = self._clean_text(venues[0] if venues else "Crossref Record", max_len=140)
            abstract = self._clean_text(re.sub(r"<[^>]+>", " ", str(item.get("abstract") or "")), max_len=600)
            out.append({
                "title": title,
                "authors": authors,
                "year": year,
                "venue": venue or "Crossref Record",
                "doi": doi or None,
                "url": item_url,
                "abstract": abstract,
                "snippet": abstract or f"{venue} ({year or 'n.d.'}) — DOI: {doi or 'N/A'}",
                "source": "crossref",
                "verification_status": "VERIFIED",
            })
        return out

    def _search_openalex(self, query: str, rows: int = 4) -> List[Dict[str, Any]]:
        encoded = urllib.parse.quote(query.strip()[:200])
        url = f"https://api.openalex.org/works?search={encoded}&per-page={rows}"
        data = self._fetch_json(url)
        items = (data or {}).get("results") or []
        out: List[Dict[str, Any]] = []
        for item in items:
            title = self._clean_text(str(item.get("title") or ""), max_len=240)
            doi_raw = str(item.get("doi") or "").strip()
            doi = doi_raw.replace("https://doi.org/", "").replace("http://doi.org/", "").strip()
            loc_url = ((item.get("primary_location") or {}).get("landing_page_url")) or item.get("id") or ""
            item_url = doi_raw or str(loc_url).strip()
            if item_url and not retrieval_guard.validate_external_url(item_url):
                item_url = f"https://doi.org/{doi}" if doi else str(item.get("id") or "")
            if not title or not item_url or not retrieval_guard.validate_external_url(item_url):
                continue
            authors = [
                str((auth.get("author") or {}).get("display_name") or "").strip()
                for auth in (item.get("authorships") or [])[:6]
                if (auth.get("author") or {}).get("display_name")
            ]
            year = item.get("publication_year")
            venue = self._clean_text(
                str((((item.get("primary_location") or {}).get("source")) or {}).get("display_name") or "OpenAlex"),
                max_len=140,
            )
            abstract = self._reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
            out.append({
                "title": title,
                "authors": authors,
                "year": year,
                "venue": venue or "OpenAlex",
                "doi": doi or None,
                "url": item_url,
                "abstract": abstract,
                "snippet": abstract or f"{venue} ({year or 'n.d.'})",
                "source": "openalex",
                "verification_status": "VERIFIED",
            })
        return out

    def _search_arxiv(self, query: str, rows: int = 4) -> List[Dict[str, Any]]:
        encoded = urllib.parse.quote(query.strip()[:200])
        url = f"https://export.arxiv.org/api/query?search_query=all:{encoded}&start=0&max_results={rows}"
        xml_text = self._fetch_text(url)
        if not xml_text:
            return []

        def _tag_text(block: str, tag: str) -> str:
            m = re.search(rf"<{tag}\b[^>]*>(.*?)</{tag}>", block, re.DOTALL | re.IGNORECASE)
            return html.unescape(m.group(1)).strip() if m else ""

        out: List[Dict[str, Any]] = []
        for entry_match in re.finditer(r"<entry\b[^>]*>(.*?)</entry>", xml_text, re.DOTALL | re.IGNORECASE):
            block = entry_match.group(1)
            title = self._clean_text(_tag_text(block, "title"), max_len=240)
            abs_url = _tag_text(block, "id")
            if not title or not abs_url or not retrieval_guard.validate_external_url(abs_url):
                continue
            authors = [
                self._clean_text(html.unescape(nm), max_len=80)
                for nm in re.findall(r"<author\b[^>]*>.*?<name\b[^>]*>(.*?)</name>.*?</author>", block, re.DOTALL | re.IGNORECASE)[:6]
            ]
            pub = _tag_text(block, "published")[:4]
            year = int(pub) if pub.isdigit() else None
            abstract = self._clean_text(_tag_text(block, "summary"), max_len=600)
            out.append({
                "title": title,
                "authors": [a for a in authors if a],
                "year": year,
                "venue": "arXiv Preprint",
                "doi": None,
                "url": abs_url,
                "abstract": abstract,
                "snippet": abstract or f"arXiv ({year or 'n.d.'})",
                "source": "arxiv",
                "verification_status": "VERIFIED",
            })
        return out

    def _search_semanticscholar(self, query: str, rows: int = 4) -> List[Dict[str, Any]]:
        encoded = urllib.parse.quote(query.strip()[:200])
        url = (
            "https://api.semanticscholar.org/graph/v1/paper/search"
            f"?query={encoded}&limit={rows}&fields=title,authors,year,venue,externalIds,url,abstract"
        )
        data = self._fetch_json(url)
        items = (data or {}).get("data") or []
        out: List[Dict[str, Any]] = []
        for item in items:
            title = self._clean_text(str(item.get("title") or ""), max_len=240)
            item_url = str(item.get("url") or "").strip()
            doi = str(((item.get("externalIds") or {}).get("DOI")) or "").strip()
            if not item_url and doi:
                item_url = f"https://doi.org/{doi}"
            if not title or not item_url or not retrieval_guard.validate_external_url(item_url):
                continue
            authors = [str(a.get("name") or "").strip() for a in (item.get("authors") or [])[:6] if a.get("name")]
            year = item.get("year")
            venue = self._clean_text(str(item.get("venue") or "Semantic Scholar"), max_len=140)
            abstract = self._clean_text(str(item.get("abstract") or ""), max_len=600)
            out.append({
                "title": title,
                "authors": authors,
                "year": year,
                "venue": venue or "Semantic Scholar",
                "doi": doi or None,
                "url": item_url,
                "abstract": abstract,
                "snippet": abstract or f"{venue} ({year or 'n.d.'})",
                "source": "semanticscholar",
                "verification_status": "VERIFIED",
            })
        return out

    def is_academically_relevant(self, title: str, snippet: str, url: str, domain: str = "General") -> bool:
        """Strictly filter out non-academic pop culture, commercial software, and disallowed URLs."""
        if url and not retrieval_guard.validate_external_url(url):
            audit_logger.log_event(
                event_type="external_url_blocked",
                outcome="filtered",
                severity="low",
                details={"url": url[:100]},
            )
            return False
        combined = f"{title} {snippet} {url}".lower()

        for noise in self.noise_keywords:
            if re.search(r"\b" + re.escape(noise) + r"\b", combined):
                is_hard_academic_domain = any(
                    dom in url.lower()
                    for dom in [
                        "arxiv.org", "biorxiv.org", "medrxiv.org", "pubmed.ncbi.nlm.nih.gov",
                        "nature.com", "ieee.org", "acm.org", "sciencedirect.com",
                        "openalex.org", "crossref.org", "doi.org", "semanticscholar.org",
                    ]
                )
                if not is_hard_academic_domain:
                    return False

        academic_signal = any(k in combined for k in self.academic_keywords)
        academic_url = any(
            dom in url.lower()
            for dom in [
                "arxiv.org", "biorxiv.org", "medrxiv.org", "pubmed", "ncbi.nlm.nih.gov",
                "nature.com", "ieee.org", "acm.org", "sciencedirect.com", "semanticscholar.org",
                "openalex.org", "doi.org", "crossref.org", "researchgate.net", "springer.com",
                "frontiersin.org", "mdpi.com", "jstor.org", "pnas.org", "openreview.net",
                "cell.com", "thelancet.com", "nber.org",
            ]
        )
        return academic_signal or academic_url

    @staticmethod
    def verify_publications(records: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Partition external records into VERIFIED authoritative metadata vs UNVERIFIED."""
        verified: List[Dict[str, Any]] = []
        unverified: List[Dict[str, Any]] = []
        seen_keys = set()

        for rec in records:
            title = str(rec.get("title") or "").strip()
            url = str(rec.get("url") or "").strip()
            doi = str(rec.get("doi") or "").strip()
            source = str(rec.get("source") or "").lower()
            key = (title.lower(), doi.lower() or url.lower())
            if not title or key in seen_keys:
                continue
            seen_keys.add(key)

            has_valid_url = bool(url) and retrieval_guard.validate_external_url(url)
            is_authoritative_source = source in {"crossref", "openalex", "arxiv", "semanticscholar"}
            if has_valid_url and (is_authoritative_source or doi or rec.get("verification_status") == "VERIFIED"):
                norm = dict(rec)
                norm["verification_status"] = "VERIFIED"
                norm.setdefault("authors", [])
                norm.setdefault("year", None)
                norm.setdefault("venue", norm.get("source", "Academic Repository"))
                norm.setdefault("doi", doi or None)
                norm.setdefault("abstract", norm.get("snippet", ""))
                verified.append(norm)
            else:
                bad = dict(rec)
                bad["verification_status"] = "UNVERIFIED"
                unverified.append(bad)

        return {
            "verified": verified,
            "unverified": unverified,
            "verified_count": len(verified),
            "unverified_count": len(unverified),
        }

    def search_authoritative_sources(self, query: str, domain: str = "General", max_results: int = 5) -> List[Dict[str, Any]]:
        """Query OpenAlex, Crossref, arXiv, and Semantic Scholar for verifiable publication metadata."""
        collected: List[Dict[str, Any]] = []
        for fn in (self._search_openalex, self._search_crossref, self._search_arxiv, self._search_semanticscholar):
            if len(collected) >= max_results:
                break
            try:
                hits = fn(query, rows=3)
                for h in hits:
                    if retrieval_guard.validate_external_url(h.get("url", "")):
                        collected.append(h)
            except Exception:
                continue
        return self.verify_publications(collected)["verified"][:max_results]

    def search_external(self, query: str, domain: str = "General") -> List[Dict[str, Any]]:
        """Search authoritative academic repositories first, then optional search APIs; never fabricate papers."""
        clean_q = re.sub(r"\s+", " ", (query or "").strip())
        if not clean_q:
            return []

        # 1. Authoritative scholarly APIs (OpenAlex, Crossref, arXiv, Semantic Scholar)
        auth_results = self.search_authoritative_sources(clean_q, domain=domain, max_results=5)
        if auth_results:
            return auth_results

        # 2. Optional Tavily web search with allowlist & verification check
        if self.tavily:
            tavily_results = self._search_tavily(f"{clean_q} research paper {domain}")
            filtered = [r for r in tavily_results if self.is_academically_relevant(r["title"], r["snippet"], r["url"], domain)]
            if filtered:
                return filtered

        # 3. Optional DuckDuckGo academic search
        ddg_results = self._search_duckduckgo(f"{clean_q} site:arxiv.org OR site:semanticscholar.org OR site:openalex.org")
        filtered = [r for r in ddg_results if self.is_academically_relevant(r["title"], r["snippet"], r["url"], domain)]
        if filtered:
            return filtered

        # Offline or rate-limited: honestly return empty list instead of fabricating synthetic references
        return []

    def _search_tavily(self, query: str) -> List[Dict[str, Any]]:
        """Search via Tavily API."""
        try:
            res = self.tavily.search(query=query, search_depth="basic", max_results=8)
            results = []
            for r in res.get("results", []):
                clean_snip = self._clean_text(r.get("content", ""), max_len=400)
                results.append({
                    "title": self._clean_text(r.get("title", "Research Publication"), max_len=240),
                    "authors": [],
                    "year": None,
                    "venue": "Tavily Academic Web Search",
                    "doi": None,
                    "url": r.get("url", ""),
                    "abstract": clean_snip,
                    "snippet": clean_snip,
                    "source": "tavily",
                    "verification_status": "UNVERIFIED",
                })
            return results
        except Exception as e:
            print(f"Tavily search notice: {e}")
            return []

    def _search_duckduckgo(self, query: str) -> List[Dict[str, Any]]:
        """Search using ddgs safely."""
        try:
            try:
                from ddgs import DDGS
            except ImportError:
                from duckduckgo_search import DDGS

            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=8):
                    if r.get("title") and r.get("href"):
                        clean_snip = self._clean_text(r.get("body", ""), max_len=400)
                        results.append({
                            "title": self._clean_text(r.get("title", "Research Publication"), max_len=240),
                            "authors": [],
                            "year": None,
                            "venue": "Academic Search",
                            "doi": None,
                            "url": r.get("href", ""),
                            "abstract": clean_snip,
                            "snippet": clean_snip,
                            "source": "duckduckgo",
                            "verification_status": "UNVERIFIED",
                        })
            return results
        except Exception as e:
            print(f"DuckDuckGo search notice: {e}")
            return []

    def _generate_scholarly_fallback(self, query: str, domain: str) -> List[Dict[str, Any]]:
        """Disabled synthetic bibliography generator: returns empty list rather than fabricating references."""
        return []