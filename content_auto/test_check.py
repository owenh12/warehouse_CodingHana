import copy

import pytest

from check import calc, check, threads_length

GOOD = {
    "platform": "threads", "title": "", "added_value": "계산",
    "body": "시험 제품은 13개, 두 배로 늘리면 26개입니다.",
    "claims": [{"n": ["13"], "s": ["A", "B"]}, {"n": ["26"], "calc": "13*2"}],
    "sources": {
        "A": {"url": "https://a.kr/1", "opened": True, "excerpt": "하나 둘 셋 넷 다섯 여섯 일곱 여덟 아홉"},
        "B": {"url": "https://b.kr/1", "opened": True},
    },
}
LINK = {"링크ID": "L1", "주소": "https://link.example/x"}


def run(others=None, links=(), employer="가나다상사", probe=lambda u: "정상", **change):
    d = copy.deepcopy(GOOD)
    d.update(change)
    return check(d, others or {}, list(links), employer, probe)


def test_good_passes():
    assert run()["판정"] == "통과"


@pytest.mark.parametrize("body, reason", [
    ("시험 제품은 13개, 가격은 999원입니다.", "출처 없는 수치: 999"),
    ("13개 중 하나를 써보니 좋았습니다.", "직접 써 본 듯한 표현"),
    ("13개. 하나 둘 셋 넷 다섯 여섯 일곱 여덟", "8단어 연속 일치"),
    ("13" + "가" * 500, "글자 수 초과"),
])
def test_bad_body_fails(body, reason):
    r = run(body=body)
    assert r["판정"] == "실패" and any(reason in f for f in r["실패"])


def test_same_domain_twice_is_one_source():
    s = copy.deepcopy(GOOD["sources"])
    s["B"]["url"] = "https://a.kr/2"
    assert any("출처 2개 미만" in f for f in run(sources=s)["실패"])


def test_wrong_calculation_fails():
    c = [{"n": ["13"], "s": ["A", "B"]}, {"n": ["26"], "calc": "13*3"}]
    assert any("계산 불일치" in f for f in run(claims=c)["실패"])


def test_disclosure_must_be_on_first_line():
    body = "제품 13개\nhttps://link.example/x"
    assert "첫 줄에 수수료 고지 없음" in run(body=body, links=[LINK])["실패"]
    assert run(body="수수료를 받을 수 있습니다.\n" + body, links=[LINK])["판정"] == "통과"


def test_duplicate_fails():
    assert run(others={"old": GOOD["body"]})["판정"] == "실패"


def test_links():
    body = "제품 13개 https://c.kr/x"
    assert run(body=body, probe=lambda u: "깨짐")["판정"] == "실패"
    assert run(body=body, probe=lambda u: "확인 불가")["판정"] == "보류"


def test_sensitive_and_employer_go_to_human():
    assert run(body="13개 주식 이야기")["판정"] == "사람 확인"
    assert run(body="가나다상사 제품 13개")["판정"] == "사람 확인"


def test_missing_employer_or_unopened_sources_hold():
    assert run(employer=None)["판정"] == "보류"
    s = copy.deepcopy(GOOD["sources"])
    s["B"]["opened"] = False
    assert run(sources=s)["판정"] == "보류"


def test_helpers():
    assert threads_length("가a🙂") == 6
    with pytest.raises(ValueError):
        calc("__import__('os')")
