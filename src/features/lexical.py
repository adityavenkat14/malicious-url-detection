"""Hand-crafted lexical URL features for the Random Forest baseline (Model C).

All features are computed from the URL string only (no DNS/WHOIS/content lookups), so the
RF sees the same information as the URLNet models. Feature definitions are listed in
``FEATURE_DESCRIPTIONS`` and documented in docs/METHODOLOGY.md.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.preprocessing.url_normalize import is_ip_host, public_suffix, registered_domain, shannon_entropy, split_url

# Generic action/lure words frequently used in phishing URLs. Deliberately excludes brand names
# to limit dataset-specific shortcuts. Matching is case-insensitive substring matching.
SUSPICIOUS_KEYWORDS = [
    "login", "logon", "signin", "sign-in", "verify", "verification", "validate", "account", "update", "secure",
    "security", "confirm", "password", "passwd", "credential", "banking", "wallet", "billing", "invoice",
    "payment", "suspend", "unlock", "recover", "restore", "authenticate", "auth", "webscr", "cmd=", "support",
    "customer", "service", "alert", "limited", "free", "bonus", "lucky", "gift", "claim", "reward", "wp-admin",
    "wp-content", "wp-includes", ".php", "admin", "dropbox", "docs", "share", "mailbox", "webmail", "office",
]
SHORTENER_DOMAINS = {"bit.ly", "goo.gl", "tinyurl.com", "t.co", "ow.ly", "is.gd", "buff.ly", "rebrand.ly",
                     "cutt.ly", "shorturl.at", "rb.gy", "tiny.cc", "bit.do", "s.id", "t.ly", "v.gd"}
SPECIAL_RE = re.compile(r"[^A-Za-z0-9]")
TOKEN_SPLIT_RE = re.compile(r"[^A-Za-z0-9]+")

FEATURE_DESCRIPTIONS = {
    "url_length": "number of characters in the URL",
    "hostname_length": "characters in the hostname",
    "registered_domain_length": "characters in eTLD+1 (Public Suffix List snapshot)",
    "tld_length": "characters in the public suffix",
    "path_length": "characters in the path",
    "query_length": "characters in the query string",
    "fragment_length": "characters in the fragment",
    "num_dots": "count of '.' in the URL",
    "num_hyphens": "count of '-' in the URL",
    "num_underscores": "count of '_'",
    "num_slashes": "count of '/'",
    "num_digits": "count of digits",
    "num_letters": "count of ASCII letters",
    "num_uppercase": "count of upper-case letters",
    "num_special_chars": "count of non-alphanumeric characters",
    "num_at": "count of '@'",
    "num_question": "count of '?'",
    "num_equals": "count of '='",
    "num_ampersand": "count of '&'",
    "num_percent": "count of '%' (percent-encoding)",
    "num_tilde": "count of '~'",
    "digit_ratio": "digits / URL length",
    "special_char_ratio": "special characters / URL length",
    "hostname_num_dots": "dots in hostname",
    "hostname_num_hyphens": "hyphens in hostname",
    "hostname_num_digits": "digits in hostname",
    "num_subdomains": "labels left of the registered domain (www counts)",
    "has_ip_address": "hostname is an IPv4/IPv6 literal or integer/hex-encoded IPv4",
    "has_port": "explicit port in the authority",
    "has_userinfo": "user-info ('user@') present in the authority",
    "is_https": "scheme is https",
    "has_punycode": "hostname contains an 'xn--' label",
    "is_shortener": "registered domain is a known URL shortener",
    "path_depth": "number of non-empty path segments",
    "num_query_params": "number of '&'-separated query parameters",
    "double_slash_in_path": "'//' appears after the scheme",
    "has_file_extension": "last path segment has a file extension",
    "num_tokens": "number of alphanumeric tokens",
    "longest_token_length": "length of the longest alphanumeric token",
    "avg_token_length": "mean alphanumeric token length",
    "url_entropy": "Shannon entropy (bits/char) of the full URL",
    "hostname_entropy": "Shannon entropy of the hostname",
    "num_suspicious_keywords": "number of distinct suspicious keywords present (case-insensitive)",
    "has_suspicious_keyword": "at least one suspicious keyword present",
}
FEATURE_NAMES = list(FEATURE_DESCRIPTIONS)


def extract_features(url: str) -> dict:
    p = split_url(url)
    host = p.hostname or ""
    low = url.lower()
    n = max(len(url), 1)
    rd = registered_domain(host) if host else ""
    ip = is_ip_host(host)
    if host and not ip and rd and host.endswith(rd):
        sub = host[: -len(rd)].rstrip(".")
        num_sub = len(sub.split(".")) if sub else 0
    else:
        num_sub = 0
    tokens = [t for t in TOKEN_SPLIT_RE.split(url) if t]
    after_scheme = url.split("://", 1)[1] if "://" in url else url
    segs = [s for s in p.path.split("/") if s]
    last = segs[-1] if segs else ""
    kw = [k for k in SUSPICIOUS_KEYWORDS if k in low]
    n_digits = sum(ch.isdigit() for ch in url)
    n_special = len(SPECIAL_RE.findall(url))
    return {
        "url_length": len(url),
        "hostname_length": len(host),
        "registered_domain_length": len(rd),
        "tld_length": len(public_suffix(host)),
        "path_length": len(p.path),
        "query_length": len(p.query),
        "fragment_length": len(p.fragment),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_underscores": url.count("_"),
        "num_slashes": url.count("/"),
        "num_digits": n_digits,
        "num_letters": sum(ch.isascii() and ch.isalpha() for ch in url),
        "num_uppercase": sum(ch.isupper() for ch in url),
        "num_special_chars": n_special,
        "num_at": url.count("@"),
        "num_question": url.count("?"),
        "num_equals": url.count("="),
        "num_ampersand": url.count("&"),
        "num_percent": url.count("%"),
        "num_tilde": url.count("~"),
        "digit_ratio": n_digits / n,
        "special_char_ratio": n_special / n,
        "hostname_num_dots": host.count("."),
        "hostname_num_hyphens": host.count("-"),
        "hostname_num_digits": sum(ch.isdigit() for ch in host),
        "num_subdomains": num_sub,
        "has_ip_address": int(ip),
        "has_port": int(bool(p.port)),
        "has_userinfo": int(bool(p.userinfo)),
        "is_https": int(p.scheme == "https"),
        "has_punycode": int("xn--" in host),
        "is_shortener": int(rd in SHORTENER_DOMAINS),
        "path_depth": len(segs),
        "num_query_params": len([q for q in p.query.split("&") if q]) if p.query else 0,
        "double_slash_in_path": int("//" in after_scheme),
        "has_file_extension": int(bool(re.search(r"\.[A-Za-z0-9]{1,5}$", last))),
        "num_tokens": len(tokens),
        "longest_token_length": max((len(t) for t in tokens), default=0),
        "avg_token_length": float(np.mean([len(t) for t in tokens])) if tokens else 0.0,
        "url_entropy": shannon_entropy(url),
        "hostname_entropy": shannon_entropy(host),
        "num_suspicious_keywords": len(kw),
        "has_suspicious_keyword": int(bool(kw)),
    }


def extract_feature_frame(urls) -> pd.DataFrame:
    rows = [extract_features(str(u)) for u in urls]
    df = pd.DataFrame(rows, columns=FEATURE_NAMES)
    return df.fillna(0.0).astype(np.float32)
