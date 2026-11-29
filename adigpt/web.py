"""Optional web search, off unless toggled per message (queries leave the machine when it is used).

Backends, chosen by environment variables (both use httpx only, no extra package):
- SearXNG (default): your own instance, `ADIGPT_SEARXNG_URL=http://127.0.0.1:8888`. Enable the `json`
  format in its settings.yml (`search.formats: [html, json]`).
- Brave Search API (official, needs a key): `ADIGPT_WEB_BACKEND=brave` and `BRAVE_SEARCH_API_KEY`.
  Keep the key in your environment or `.env`, never in the repository.

Result pages are fetched only from public addresses (no localhost, private networks or cloud metadata),
re-checked on every redirect, and cleaned with trafilatura.
"""
from __future__ import annotations

import asyncio
import ipaddress
import os
import socket
from urllib.parse import urljoin, urlsplit

import httpx

PAGE_CHARS = 2500
MAX_REDIRECTS = 5
UA = "Mozilla/5.0 (X11; Linux x86_64) adi-gpt/0.1 (personal assistant)"


class WebSearchUnavailable(RuntimeError):
    pass


async def _searxng(base: str, query: str, n: int) -> list[dict]:
    async with httpx.AsyncClient(timeout=10.0, headers={"User-Agent": UA}) as client:
        r = await client.get(base.rstrip("/") + "/search", params={"q": query, "format": "json"})
    if r.status_code == 403:
        raise WebSearchUnavailable(
            "SearXNG refused JSON output: add `json` to search.formats in settings.yml")
    r.raise_for_status()
    return [{"title": x.get("title") or x.get("url", ""), "url": x.get("url", ""),
             "text": x.get("content", "")} for x in r.json().get("results", [])[:n] if x.get("url")]


BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"


async def _brave(key: str, query: str, n: int) -> list[dict]:
    async with httpx.AsyncClient(timeout=10.0) as client:
        r = await client.get(BRAVE_URL, params={"q": query, "count": n},
                             headers={"X-Subscription-Token": key, "Accept": "application/json"})
    if r.status_code in (401, 403):
        raise WebSearchUnavailable("Brave Search API refused the key (check BRAVE_SEARCH_API_KEY)")
    r.raise_for_status()
    results = (r.json().get("web") or {}).get("results", [])
    return [{"title": x.get("title") or x.get("url", ""), "url": x.get("url", ""),
             "text": x.get("description", "")} for x in results[:n] if x.get("url")]


async def search(query: str, n: int, env: dict | None = None) -> list[dict]:
    env = os.environ if env is None else env
    if env.get("ADIGPT_WEB_BACKEND", "searxng").lower() == "brave":
        key = env.get("BRAVE_SEARCH_API_KEY", "")
        if not key:
            raise WebSearchUnavailable("ADIGPT_WEB_BACKEND=brave needs BRAVE_SEARCH_API_KEY")
        return await _brave(key, query, n)
    base = env.get("ADIGPT_SEARXNG_URL", "")
    if not base:
        raise WebSearchUnavailable(
            "set ADIGPT_SEARXNG_URL to your SearXNG instance, or use the Brave backend")
    return await _searxng(base, query, n)


def is_public_url(url: str) -> bool:
    """http(s) URL whose host resolves only to public addresses."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    try:
        infos = socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))
    except socket.gaierror:
        return False
    return all(ipaddress.ip_address(info[4][0]).is_global for info in infos)


async def _fetch(client: httpx.AsyncClient, url: str) -> str:
    try:
        for _ in range(MAX_REDIRECTS + 1):
            if not await asyncio.to_thread(is_public_url, url):
                return ""
            r = await client.get(url)
            if not r.is_redirect:
                break
            url = urljoin(url, r.headers.get("location", ""))
        else:
            return ""
        if r.status_code != 200 or "html" not in r.headers.get("content-type", ""):
            return ""
        import trafilatura
        text = await asyncio.to_thread(trafilatura.extract, r.text)
        return (text or "")[:PAGE_CHARS]
    except Exception:  # noqa: BLE001 - a failed page just falls back to its snippet
        return ""


async def web_search(query: str, n: int = 4, fetch_pages: bool = True) -> list[dict]:
    """Return sources shaped like document hits: title, url, text, kind='web'."""
    results = await search(query, n)
    if fetch_pages and results:
        async with httpx.AsyncClient(timeout=8.0, follow_redirects=False,
                                     headers={"User-Agent": UA}) as client:
            pages = await asyncio.gather(*[_fetch(client, r["url"]) for r in results])
        for r, page in zip(results, pages):
            if len(page) > len(r["text"]):
                r["text"] = page
    return [{**r, "heading": "", "kind": "web"} for r in results if r["text"]]
