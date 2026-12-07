"""Conservative URL normalisation and parsing.

Design goals
------------
* Keep every pattern that could carry signal (path/query case, percent-encoding,
  ``www.``, trailing slashes, fragments, ports, user-info, IP hosts).
* Only canonicalise parts that are case-insensitive by RFC 3986 (scheme, host).
* Never drop a row silently: ``normalize_url`` returns a validity flag and reason.
* The original string is always kept separately by the callers.
"""
from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import urlsplit

SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.\-]*)://")
ALLOWED_SCHEMES = {"http", "https", "ftp"}
HOST_CHARS_RE = re.compile(r"^[a-z0-9\-._~%!$&'()*+,;=\[\]: -￿]+$")
WHITESPACE_RE = re.compile(r"\s")


@dataclass(frozen=True)
class NormalizedURL:
    url: str               # normalised string used by the models
    valid: bool
    reason: str            # "ok" or why the record is invalid
    scheme_added: bool     # True when the input had no scheme and http:// was prepended
    refanged: bool         # True when defanged notation (hxxp, [.]) was reverted


def refang(s: str) -> tuple[str, bool]:
    """Undo common "defanging" (hxxp://, [.], (.), [dot]) used in threat-intel feeds."""
    orig = s
    s = re.sub(r"^hxxp", "http", s, flags=re.IGNORECASE)
    s = s.replace("[.]", ".").replace("(.)", ".").replace("[dot]", ".").replace("[:]", ":")
    return s, s != orig


def normalize_url(raw, add_missing_scheme: bool = True, do_refang: bool = True, max_length: int = 4096) -> NormalizedURL:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return NormalizedURL("", False, "empty", False, False)
    s = str(raw).strip().strip('"').strip("'").strip()
    if not s:
        return NormalizedURL("", False, "empty", False, False)
    refanged = False
    if do_refang:
        s, refanged = refang(s)
    if WHITESPACE_RE.search(s):
        return NormalizedURL(s, False, "contains_whitespace", False, refanged)
    if len(s) > max_length:
        return NormalizedURL(s, False, "too_long", False, refanged)

    scheme_added = False
    m = SCHEME_RE.match(s)
    if not m:
        if s.startswith("//"):
            s = "http:" + s
        elif add_missing_scheme:
            s = "http://" + s
        else:
            return NormalizedURL(s, False, "missing_scheme", False, refanged)
        scheme_added = True
        m = SCHEME_RE.match(s)
    scheme = m.group(1).lower()
    if scheme not in ALLOWED_SCHEMES:
        return NormalizedURL(s, False, "unsupported_scheme", scheme_added, refanged)

    rest = s[m.end():]
    # authority ends at the first '/', '?' or '#'
    cut = len(rest)
    for ch in "/?#":
        i = rest.find(ch)
        if i != -1:
            cut = min(cut, i)
    authority, tail = rest[:cut], rest[cut:]
    if "@" in authority:
        userinfo, hostport = authority.rsplit("@", 1)
        authority = userinfo + "@" + hostport.lower()
    else:
        authority = authority.lower()
    norm = f"{scheme}://{authority}{tail}"

    host = get_hostname(norm)
    if not host:
        return NormalizedURL(norm, False, "no_host", scheme_added, refanged)
    if not HOST_CHARS_RE.match(host) or ".." in host or host.startswith("."):
        return NormalizedURL(norm, False, "invalid_host", scheme_added, refanged)
    if "." not in host and not _is_ip(host) and host != "localhost":
        return NormalizedURL(norm, False, "host_without_dot", scheme_added, refanged)
    return NormalizedURL(norm, True, "ok", scheme_added, refanged)


# --------------------------------------------------------------------------- parsing helpers
@dataclass(frozen=True)
class URLParts:
    scheme: str
    hostname: str
    port: str
    path: str
    query: str
    fragment: str
    userinfo: str


def split_url(url: str) -> URLParts:
    """Robust URL split that never raises (bad IPv6 literals etc. fall back to regex)."""
    try:
        sp = urlsplit(url)
        host = sp.hostname or ""
        try:
            port = str(sp.port) if sp.port is not None else ""
        except ValueError:
            port = ""
        userinfo = sp.netloc.rsplit("@", 1)[0] if "@" in sp.netloc else ""
        return URLParts(sp.scheme, host, port, sp.path, sp.query, sp.fragment, userinfo)
    except ValueError:
        m = re.match(r"^([a-zA-Z][a-zA-Z0-9+.\-]*)://([^/?#]*)([^?#]*)(\?[^#]*)?(#.*)?$", url)
        if not m:
            return URLParts("", "", "", url, "", "", "")
        auth = m.group(2)
        userinfo = auth.rsplit("@", 1)[0] if "@" in auth else ""
        hostport = auth.rsplit("@", 1)[-1]
        host = hostport.split(":")[0].lower()
        return URLParts(m.group(1).lower(), host, "", m.group(3) or "", (m.group(4) or "")[1:], (m.group(5) or "")[1:], userinfo)


def get_hostname(url: str) -> str:
    return split_url(url).hostname.rstrip(".")


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def is_ip_host(host: str) -> bool:
    """IPv4/IPv6 literal, or obfuscated integer / hex IPv4 forms (e.g. 3232235777, 0xC0A80101)."""
    if not host:
        return False
    if _is_ip(host):
        return True
    if re.fullmatch(r"\d{8,10}", host):
        return int(host) <= 0xFFFFFFFF
    if re.fullmatch(r"0x[0-9a-fA-F]{1,8}", host):
        return True
    if re.fullmatch(r"(0x[0-9a-f]+|\d+)(\.(0x[0-9a-f]+|\d+)){3}", host, flags=re.IGNORECASE):
        return True
    return False


@lru_cache(maxsize=1)
def _tld_extractor():
    import tldextract

    # suffix_list_urls=() -> use the snapshot bundled with tldextract: offline + reproducible
    return tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)


def registered_domain(host_or_url: str) -> str:
    """eTLD+1 using the bundled Public Suffix List snapshot; IP hosts return the IP."""
    host = get_hostname(host_or_url) if "://" in host_or_url else host_or_url.lower().rstrip(".")
    if not host:
        return ""
    if is_ip_host(host):
        return host
    ext = _tld_extractor()(host)
    if ext.domain and ext.suffix:
        return f"{ext.domain}.{ext.suffix}"
    return host


def public_suffix(host: str) -> str:
    if not host or is_ip_host(host):
        return ""
    return _tld_extractor()(host).suffix


def near_duplicate_key(url: str) -> str:
    """Aggressive key for near-duplicate detection (NOT used as model input).

    Lower-cased; scheme, leading ``www.``, query, fragment and trailing slash removed;
    every digit run replaced by ``0``.
    """
    u = url.lower()
    u = re.sub(r"^[a-z][a-z0-9+.\-]*://", "", u)
    u = re.sub(r"^www\d*\.", "", u)
    u = u.split("#", 1)[0].split("?", 1)[0].rstrip("/")
    return re.sub(r"\d+", "0", u)


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())
