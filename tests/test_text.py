"""Text cleaning is shared by training and serving, so its behaviour is pinned down here."""
import pytest

from src.text import clean_text, normalize_arabic


@pytest.mark.parametrize("raw, expected", [
    ("RT @user: مبروك يا مصر", "مبروك يا مصر"),                        # retweet marker + mention
    ("شوف الخبر https://t.co/abc123 ده", "شوف الخبر ده"),               # URL
    ("#يوم_حلو جدا", "يوم حلو جدا"),                                     # hashtag keeps its words
    ("جمييييييل", "جمييل"),                                              # elongation -> 2 repeats
    ("الْعَرَبِيَّة", "العربية"),                                        # diacritics
    ("جـــميل", "جميل"),                                                 # tatweel
    ("  كلام   كتير \n هنا ", "كلام كتير هنا"),                          # whitespace
    ("😂😂😂😂", "😂😂"),                                                # emoji elongation too
])
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_clean_text_keeps_spelling():
    # orthographic variants are left alone for the transformer
    assert clean_text("أحمد مدرسة على") == "أحمد مدرسة على"


def test_normalize_arabic():
    assert normalize_arabic("أحمد إيمان آخر مدرسة على مسؤول رئيس") == "احمد ايمان اخر مدرسه علي مسوول رييس"
