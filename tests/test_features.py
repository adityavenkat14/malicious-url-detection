from src.features.lexical import FEATURE_NAMES, extract_feature_frame, extract_features


def test_feature_values_basic():
    f = extract_features("https://login.secure.example.co.uk/a/b/verify.php?x=1&y=2")
    assert f["is_https"] == 1
    assert f["hostname_length"] == len("login.secure.example.co.uk")
    assert f["registered_domain_length"] == len("example.co.uk")
    assert f["num_subdomains"] == 2
    assert f["path_depth"] == 3
    assert f["num_query_params"] == 2
    assert f["has_ip_address"] == 0
    assert f["has_suspicious_keyword"] == 1 and f["num_suspicious_keywords"] >= 3
    assert f["has_file_extension"] == 1
    assert f["num_dots"] == 5


def test_ip_port_userinfo_counts():
    f = extract_features("http://admin@192.168.1.10:8080/x-y_z/~u/%20")
    assert f["has_ip_address"] == 1 and f["has_port"] == 1 and f["has_userinfo"] == 1
    assert f["num_hyphens"] == 1 and f["num_underscores"] == 1 and f["num_tilde"] == 1 and f["num_percent"] == 1
    assert f["is_https"] == 0
    assert f["num_subdomains"] == 0
    assert f["num_digits"] == sum(c.isdigit() for c in "http://admin@192.168.1.10:8080/x-y_z/~u/%20")


def test_frame_shape_and_no_nans():
    df = extract_feature_frame(["http://a.example.com", "not a url", "", "https://xn--pple-43d.com/"])
    assert list(df.columns) == FEATURE_NAMES
    assert len(df) == 4 and not df.isna().any().any()
    assert df.loc[3, "has_punycode"] == 1


def test_entropy_feature():
    assert extract_features("http://aaaa")["hostname_entropy"] == 0.0
    assert extract_features("http://ab")["hostname_entropy"] == 1.0
