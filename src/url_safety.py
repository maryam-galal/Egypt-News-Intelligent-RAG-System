"""Public URL, redirect, response-size, and local-path containment guards.

Prevents SSRF (file://, loopback, RFC1918 private networks, link-local / cloud
metadata IPs, and unsafe HTTP redirects), unbounded response reads, and path
traversal across the newspaper scraper, on-demand discovery, and public
YouTube transcript fetchers.
"""
from __future__ import annotations

import ipaddress
import socket
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterable, Sequence

DEFAULT_MAX_RESPONSE_BYTES = 10 * 1024 * 1024  # 10 MB

_BLOCKED_HOSTNAMES = frozenset({
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata.google.internal",
    "metadata",
})


class UnsafeURLError(ValueError):
    """Raised when a URL fails scheme, host, IP, or allowlist validation."""


def _is_unsafe_ip(ip_text: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_text)
    except ValueError:
        return False
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _host_matches_allowed(host: str, allowed_domains: Iterable[str], *, allow_subdomains: bool = True) -> bool:
    normalized_host = host.lower().rstrip(".")
    for raw_domain in allowed_domains:
        domain = str(raw_domain or "").strip().lower().rstrip(".")
        if not domain:
            continue
        if normalized_host == domain:
            return True
        if allow_subdomains and normalized_host.endswith("." + domain):
            return True
    return False


def validate_public_http_url(
    url: str,
    *,
    allowed_domains: Sequence[str] | None = None,
    allow_subdomains: bool = True,
    resolve_dns: bool = True,
) -> str:
    """Validate that ``url`` is a public http(s) URL safe to fetch."""
    cleaned = str(url or "").strip()
    if not cleaned:
        raise UnsafeURLError("URL is empty")
    if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise UnsafeURLError("URL contains illegal control characters")

    parsed = urllib.parse.urlsplit(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise UnsafeURLError(f"disallowed URL scheme: {scheme or '<empty>'}")
    if parsed.username or parsed.password:
        raise UnsafeURLError("URL credentials are not allowed")

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise UnsafeURLError("URL hostname is missing")
    if host in _BLOCKED_HOSTNAMES or host.endswith(".local") or host.endswith(".internal") or host.endswith(".localhost"):
        raise UnsafeURLError(f"disallowed internal hostname: {host}")

    # Direct IP literal check (works offline without DNS)
    if _is_unsafe_ip(host):
        raise UnsafeURLError(f"disallowed non-public IP address: {host}")

    if allowed_domains is not None and not _host_matches_allowed(host, allowed_domains, allow_subdomains=allow_subdomains):
        raise UnsafeURLError(f"hostname {host} is not in the allowed domain list")

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if scheme == "https" else 80), type=socket.SOCK_STREAM)
        except socket.gaierror:
            infos = []
        for info in infos:
            addr = info[4][0] if info and len(info) >= 5 else ""
            if addr and _is_unsafe_ip(addr):
                raise UnsafeURLError(f"hostname {host} resolves to non-public IP {addr}")

    return cleaned


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, *, allowed_domains: Sequence[str] | None = None, allow_subdomains: bool = True) -> None:
        super().__init__()
        self._allowed_domains = allowed_domains
        self._allow_subdomains = allow_subdomains

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_public_http_url(
            newurl,
            allowed_domains=self._allowed_domains,
            allow_subdomains=self._allow_subdomains,
            resolve_dns=True,
        )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def safe_urlopen(
    url_or_request: str | urllib.request.Request,
    *,
    timeout: float = 20.0,
    allowed_domains: Sequence[str] | None = None,
    allow_subdomains: bool = True,
    max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
) -> tuple[str, bytes, str | None]:
    """Fetch a public HTTP(S) URL with SSRF, redirect, and response-size guards."""
    target_url = (
        url_or_request.full_url
        if isinstance(url_or_request, urllib.request.Request)
        else str(url_or_request)
    )
    validate_public_http_url(
        target_url,
        allowed_domains=allowed_domains,
        allow_subdomains=allow_subdomains,
        resolve_dns=True,
    )
    opener = urllib.request.build_opener(
        _SafeRedirectHandler(allowed_domains=allowed_domains, allow_subdomains=allow_subdomains)
    )
    with opener.open(url_or_request, timeout=timeout) as resp:
        final_url = resp.geturl()
        validate_public_http_url(
            final_url,
            allowed_domains=allowed_domains,
            allow_subdomains=allow_subdomains,
            resolve_dns=True,
        )
        raw = resp.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ValueError(f"response from {final_url} exceeded {max_bytes} bytes")
        charset = resp.headers.get_content_charset() if getattr(resp, "headers", None) else None
        return final_url, raw, charset


def validate_safe_subpath(candidate: str | Path, allowed_roots: Sequence[str | Path]) -> Path:
    """Verify that ``candidate`` resolves inside at least one allowed root directory."""
    resolved = Path(candidate).resolve()
    for root in allowed_roots:
        root_resolved = Path(root).resolve()
        try:
            resolved.relative_to(root_resolved)
            return resolved
        except ValueError:
            continue
    raise ValueError(f"path {resolved} is outside allowed directories")
