"""Text cleaning, tokenisation, stop-word handling and lemmatisation (the team's own code)."""
import importlib.util
import sys

import pytest


def _load(root, rel, name):
    spec = importlib.util.spec_from_file_location(name, root / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cleaning(root):
    return _load(root, "Preprocessing/Text_Cleaning_Safa.py", "t_cleaning")


def test_cleaning_casefold_and_whitespace(cleaning):
    assert cleaning.clean_text("  Hello   WORLD \n\t ") == "hello world"


def test_cleaning_removes_br_url_email_and_escapes(cleaning):
    out = cleaning.clean_text("Hi<br/>see https://example.com/x and mail me a@b.com\\n\\nthanks")
    assert "http" not in out and "@" not in out and "<br" not in out and "\\n" not in out
    assert out.endswith("thanks")


def test_cleaning_preserves_placeholders_and_punctuation(cleaning):
    out = cleaning.clean_text("Dear <name>, call <tel_num>? Yes!")
    assert "<name>" in out and "<tel_num>" in out and "?" in out and "!" in out


def test_cleaning_handles_missing(cleaning):
    assert cleaning.clean_text(None) == "" and cleaning.clean_text(float("nan")) == ""


def test_cleaning_does_not_tokenise_or_lemmatise(cleaning):
    # Stage 3 (Safa) only normalises text: inflected forms must stay untouched.
    assert cleaning.clean_text("Printers were failing") == "printers were failing"


def test_spacy_tokenization_stopwords_lemmas(predictor):
    out = predictor.preprocess("Printers failing", "The printers are not working and I cannot print?")
    words = out["processed_text"].split()
    assert "the" not in words and "and" not in words           # stop-words removed
    assert "printer" in words                                   # lemmatised
    assert "not" in words                                       # negation protected
    assert "?" in words                                         # '?' deliberately kept
    assert out["tokens"][0] == "printers"                       # tokenisation keeps surface forms


def test_preprocessing_reproduces_stored_processed_text(predictor, test):
    sample = test.sample(150, random_state=7)
    bad = [r.source_row_id for r in sample.itertuples()
           if predictor.preprocess(r.subject, r.body)["processed_text"] != r.processed_text]
    assert not bad, f"processed_text differs for source_row_id {bad[:5]}"


def test_missing_subject_is_handled(predictor):
    out = predictor.preprocess(float("nan"), "Cannot log in to my account")
    assert out["numeric"]["has_subject"] == 0 and out["numeric"]["subject_length"] == 0
