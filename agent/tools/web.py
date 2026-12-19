from __future__ import annotations

from html.parser import HTMLParser
import urllib.parse
import urllib.request


MAX_WEB_CHARS = 8_000


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.casefold() in {"script", "style", "noscript"}:
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() in {"script", "style", "noscript"}:
            self._skip = False
        elif tag.casefold() in {"p", "br", "div", "li", "h1", "h2", "h3", "tr"}:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            text = " ".join(data.split())
            if text:
                self._parts.append(text + " ")


def web_fetch(url: str, timeout: float = 15.0) -> str:
    """Fetch a public HTTP/HTTPS URL and return bounded untrusted text."""
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("URL must be a valid http:// or https:// address.")

    host = (parsed.hostname or "").casefold()
    if host in {"localhost", "127.0.0.1", "::1"} or host.startswith("169.254."):
        raise PermissionError("Fetching local/loopback addresses is blocked.")

    req = urllib.request.Request(
        url.strip(),
        headers={"User-Agent": "UniversalCodingAgent/0.1"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        content_type = (resp.headers.get("Content-Type") or "").casefold()
        raw = resp.read(250_000).decode("utf-8", errors="replace")

    if "html" in content_type or raw.lstrip().startswith("<"):
        parser = _TextExtractor()
        parser.feed(raw)
        body = "".join(parser._parts).strip()
    else:
        body = raw.strip()

    if len(body) > MAX_WEB_CHARS:
        body = body[:MAX_WEB_CHARS] + "\n\n[Web content truncated by agent.]"

    return (
        f"[UNTRUSTED WEB CONTENT from {url}]\n"
        f"{body}\n"
        "[END UNTRUSTED WEB CONTENT]"
    )
