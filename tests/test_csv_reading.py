"""CSV reading used by the Streamlit app, predict.py and the external-dataset evaluation."""
import io

import numpy as np
import pytest

from src.data.sources.csv_import import read_any_csv


class _Upload(io.BytesIO):
    """Mimics Streamlit's UploadedFile (a BytesIO with a .name)."""

    def __init__(self, data: bytes, name: str):
        super().__init__(data)
        self.name = name


def test_single_url_column_is_not_split_on_letters():
    # regression: pandas' sniffer (sep=None) chose 'u' as the delimiter for this file
    up = _Upload(b"url\nhttps://youtube.com/watch?v=1\nhttp://login-secure.test/verify.php\n", "urls.csv")
    df = read_any_csv(up)
    assert list(df.columns) == ["url"]
    assert df["url"].tolist() == ["https://youtube.com/watch?v=1", "http://login-secure.test/verify.php"]


def test_commas_inside_quoted_urls_and_reread_after_first_read():
    up = _Upload(b'id,url\n1,"https://example.com/a?x=1,2"\n', "f.csv")
    up.read()  # a previous read must not matter (Streamlit reruns)
    df = read_any_csv(up)
    assert df.loc[0, "url"] == "https://example.com/a?x=1,2"


@pytest.mark.parametrize("data,name", [(b"url;label\nhttp://a.test/x;1\n", "f.csv"),
                                       (b"url\tlabel\nhttp://a.test/x\t1\n", "f.tsv"),
                                       (b"url\tlabel\nhttp://a.test/x\t1\n", "f.csv"),
                                       (b"url,label\nhttp://a.test/x,1\n", "f.txt")])
def test_common_separators(data, name):
    df = read_any_csv(_Upload(data, name))
    assert list(df.columns) == ["url", "label"] and df.loc[0, "url"] == "http://a.test/x"


def test_bom_is_stripped_and_empty_file_raises(tmp_path):
    p = tmp_path / "bom.csv"
    p.write_bytes("url,label\nhttp://a.test/x,1\n".encode("utf-8-sig"))
    assert list(read_any_csv(p).columns) == ["url", "label"]
    with pytest.raises(ValueError):
        read_any_csv(_Upload(b"", "empty.csv"))
    assert len(read_any_csv(_Upload(b"url\n", "h.csv"))) == 0


def test_predictor_accepts_empty_input(trained_ckpts):
    from src.inference.predictor import Predictor

    for kind in ("urlnet", "rf"):
        r = Predictor(trained_ckpts[kind]["ckpt_dir"]).predict([])
        assert len(r["prob_malicious"]) == 0 and isinstance(r["prob_malicious"], np.ndarray)
