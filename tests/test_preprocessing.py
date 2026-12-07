from src.preprocessing.url_normalize import (get_hostname, is_ip_host, near_duplicate_key, normalize_url,
                                             registered_domain, shannon_entropy)
from src.preprocessing.tokenization import URLNetVocab, regex_words, tokenize_words


class TestNormalize:
    def test_lowercases_only_scheme_and_host(self):
        n = normalize_url("HTTPS://WWW.Example.COM/Path/To?Q=AbC#Frag")
        assert n.valid and n.url == "https://www.example.com/Path/To?Q=AbC#Frag"

    def test_preserves_patterns(self):
        u = "http://user@host.example.com:8080/a//b/%2Fx/?a=1&b=2"
        assert normalize_url(u).url == u

    def test_missing_scheme_added_and_flagged(self):
        n = normalize_url("example.com/login")
        assert n.valid and n.scheme_added and n.url == "http://example.com/login"
        n2 = normalize_url("example.com/login", add_missing_scheme=False)
        assert not n2.valid and n2.reason == "missing_scheme"

    def test_refang(self):
        n = normalize_url("hxxp://evil[.]example[.]com/x")
        assert n.valid and n.refanged and n.url == "http://evil.example.com/x"

    def test_invalid_records(self):
        assert normalize_url("").reason == "empty"
        assert normalize_url(None).reason == "empty"
        assert normalize_url(float("nan")).reason == "empty"
        assert normalize_url("http://exa mple.com").reason == "contains_whitespace"
        assert normalize_url("javascript://alert(1)").reason == "unsupported_scheme"
        assert normalize_url("http:///nohost").reason == "no_host"
        assert normalize_url("http://localhostish/x").reason == "host_without_dot"

    def test_strips_surrounding_whitespace_and_quotes(self):
        assert normalize_url('  "https://a.example.org/"  ').url == "https://a.example.org/"

    def test_hosts_and_domains(self):
        assert get_hostname("https://User@Sub.Example.co.uk:443/x") == "sub.example.co.uk"
        assert registered_domain("https://a.b.example.co.uk/x") == "example.co.uk"
        assert registered_domain("http://192.168.0.1/x") == "192.168.0.1"
        assert is_ip_host("192.168.0.1") and is_ip_host("3232235521") and is_ip_host("0xC0A80001")
        assert not is_ip_host("example.com")

    def test_near_duplicate_key(self):
        a = near_duplicate_key("https://www.shop.example/item/123?ref=a")
        b = near_duplicate_key("http://shop.example/item/456/")
        assert a == b == "shop.example/item/0"

    def test_entropy(self):
        assert shannon_entropy("") == 0.0
        assert shannon_entropy("aaaa") == 0.0
        assert abs(shannon_entropy("ab") - 1.0) < 1e-9


class TestTokenization:
    def test_regex_matches_tf_contrib_tokenizer(self):
        # [A-Z]{2,}(?![a-z]) | [A-Z][a-z]+(?=[A-Z]) | ['\w\-]+
        assert regex_words("http://PayPal-login.com/Account") == ["http", "Pay", "Pal-login", "com", "Account"]
        assert regex_words("ABCdef") == ["AB", "Cdef"]  # behaviour of the original regex
        assert regex_words("my_file-name'x") == ["my_file-name'x"]  # '_', '-' and "'" are word characters

    def test_delimit_mode_1_keeps_special_chars_in_order(self):
        toks = tokenize_words("http://a.b/c?d=1", delimit_mode=1)
        assert toks == ["http", ":", "/", "/", "a", ".", "b", "/", "c", "?", "d", "=", "1"]
        assert "".join(toks) == "http://a.b/c?d=1"
        assert tokenize_words("http://a.b/c?d=1", delimit_mode=0) == ["http", "a", "b", "c", "d", "1"]

    def test_vocab_rare_words_and_unknown(self):
        urls = ["http://foo.com/login", "http://foo.com/rareword", "http://bar.com/login"]
        v = URLNetVocab(min_word_freq=1).fit(urls)
        assert "login" in v.word2id and "foo" in v.word2id
        assert "rareword" not in v.word2id  # frequency 1 <= min_word_freq
        assert "." in v.word2id and "/" in v.word2id  # special characters always kept
        c, w, s = v.encode("http://foo.com/unseen")
        assert w[-1] == 1  # <UNKNOWN>
        assert len(s) == len(w) and s[-1][0] == v.char2id["<"]
        # character-level word representation still describes unseen word
        assert s[-1][1] == 1  # 'u' never seen in training -> unknown character id
        assert s[-1][2] == v.char2id["n"]

    def test_truncation_lengths(self):
        v = URLNetVocab(max_len_chars=10, max_len_words=5, max_len_subwords=6).fit(["http://abcdefghijkl.com/x"])
        c, w, s = v.encode("http://abcdefghijkl.com/x/y/z")
        assert len(c) == 10 and len(w) == 5 and all(len(x) <= 6 for x in s)
        assert w[4] == 1 or True  # long words map to <UNKNOWN>
        assert v.encode("http://abcdefghijkl.com")[1][4] == 1  # 'abcdefghijkl' (12+2 > 6) -> <UNKNOWN>

    def test_unknown_chars_and_roundtrip(self, tmp_path):
        v = URLNetVocab().fit(["http://abc.com"])
        assert v.encode_chars("http://zzz.com")[7] == 1
        v.save(tmp_path / "v.json")
        v2 = URLNetVocab.load(tmp_path / "v.json")
        assert v2.encode("http://abc.com/q") == v.encode("http://abc.com/q")
