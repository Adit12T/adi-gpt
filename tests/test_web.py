"""Web search backends and the public-address guard, with no network access."""
import httpx
import pytest

from adigpt import web


@pytest.fixture
def transport(monkeypatch):
    """Route every httpx.AsyncClient made by adigpt.web through a mock transport."""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "api.search.brave.com":
            return httpx.Response(200, json={"web": {"results": [
                {"title": "Moon", "url": "https://example.org/moon", "description": "384,400 km"}]}})
        return httpx.Response(200, json={"results": [
            {"title": "Moon", "url": "https://example.org/moon", "content": "384,400 km"},
            {"title": "no url"}]})

    real = httpx.AsyncClient
    monkeypatch.setattr(web.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    return seen


async def test_searxng_is_the_default(transport):
    out = await web.search("moon distance", 3, env={"ADIGPT_SEARXNG_URL": "http://127.0.0.1:8888/"})
    assert out == [{"title": "Moon", "url": "https://example.org/moon", "text": "384,400 km"}]
    assert transport[0].url.params["format"] == "json" and transport[0].url.path == "/search"


async def test_brave_sends_the_key_in_a_header_only(transport):
    out = await web.search("moon", 3, env={"ADIGPT_WEB_BACKEND": "brave", "BRAVE_SEARCH_API_KEY": "k-123"})
    assert out[0]["text"] == "384,400 km"
    assert transport[0].headers["X-Subscription-Token"] == "k-123" and "k-123" not in str(transport[0].url)


@pytest.mark.parametrize("env", [{}, {"ADIGPT_WEB_BACKEND": "brave"}])
async def test_missing_configuration_is_a_clear_error(env):
    with pytest.raises(web.WebSearchUnavailable):
        await web.search("q", 3, env=env)


@pytest.mark.parametrize("url", ["http://127.0.0.1/", "http://localhost:8000/x", "http://169.254.169.254/",
                                 "http://192.168.1.1/", "file:///etc/passwd", "ftp://example.org/"])
def test_private_and_non_http_urls_are_not_fetched(url):
    assert web.is_public_url(url) is False
