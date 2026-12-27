"""발행 전 검사. 사용법: python3 check.py 원고.json [원고.json ...]

판정: 통과 / 사람 확인 / 보류(확인하지 못한 항목 있음) / 실패
'통과'가 아닌 글은 발행하지 않는다. 확인하지 못한 것을 통과로 치지 않는다.
"""
import ast
import csv
import html
import json
import operator
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

BASE = Path(__file__).parent
THREADS_LIMIT = 500
OVERLAP_WORDS = 8
DUPLICATE_RATIO = 0.3

SENSITIVE = {
    "건강": r"건강|질병|질환|치료|증상|복용|의약|영양제|다이어트|면역|비염|아토피",
    "투자": r"주식|코인|투자|수익률|펀드|ETF|매수|매도|부동산 전망",
    "법률": r"소송|고소|판결|위법|불법|법률 상담|처벌",
    "선거": r"선거|후보자|투표|정당|대선|총선",
    "사건·사고": r"사망|피의자|경찰|화재 사고|참사|범죄|체포",
    "실명 의혹": r"의혹|폭로|논란의",
    "카드·금융": r"신용카드|체크카드|대출|금리|보험료|적금|예금",
}
FAKE_EXPERIENCE = (
    r"써\s?보니|써\s?봤|사용해\s?보니|사용해\s?봤|직접 (?:써|사용|구매|체험)"
    r"|내돈내산|제가 (?:산|쓰는|쓰던)|한 달 사용|솔직 후기"
)
DISCLOSURE = r"수수료"
URL = re.compile(r"https?://[^\s\"'<>)]+")
# 모델명(MH7000 등)은 하나의 값으로 보고, 나머지 숫자는 하나씩 본다.
TOKEN = re.compile(r"[A-Z][A-Z0-9-]*\d[A-Z0-9-]*|\d[\d,]*(?:\.\d+)?")
OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
       ast.Mult: operator.mul, ast.Div: operator.truediv}


def plain(text):
    text = re.sub(r"</(?:p|h\d|li|tr|table|ul|ol)>|<br\s*/?>", "\n", text)
    text = re.sub(r"</t[dh]>", " ", text)
    return html.unescape(re.sub(r"<[^>]+>", "", text)).strip()


def threads_length(text):
    """일반 글자는 1, 이모지는 UTF-8 바이트 수로 센다(Threads 문서 기준)."""
    return sum(len(c.encode()) if ord(c) >= 0x1F000 else 1 for c in text)


def calc(expr):
    def walk(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](walk(node.left), walk(node.right))
        raise ValueError(f"계산식에 쓸 수 없는 표현: {expr}")
    return walk(ast.parse(expr, mode="eval").body)


def number(token):
    return token.rstrip(",").replace(",", "")


def words(text):
    return re.sub(r"[^\w\s]", " ", text).split()


def shingles(text, n):
    w = words(text)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def check_numbers(text, claims, sources):
    """모든 숫자에 서로 다른 도메인의 출처 2개 이상 또는 맞는 계산식이 있어야 한다."""
    fails, known = [], set()
    for c in claims:
        values = [number(str(v)) for v in c["n"]]
        if "calc" in c:
            got = calc(c["calc"])
            for v in values:
                digits = len(v.split(".")[1]) if "." in v else 0
                if round(got + 1e-9, digits) != float(v):
                    fails.append(f"계산 불일치: {v} (계산값 {got:.4f})")
        elif "structure" not in c:  # structure: 순서 번호, 표현상 숫자
            hosts = {urlparse(sources[s]["url"]).hostname for s in c["s"]}
            if len(hosts) < 2:
                fails.append(f"출처 2개 미만: {', '.join(values)}")
        known.update(values)
    for t in dict.fromkeys(number(t) for t in TOKEN.findall(URL.sub("", text))):
        if t not in known:
            fails.append(f"출처 없는 수치: {t}")
    return fails


def check_overlap(text, sources):
    mine = shingles(text, OVERLAP_WORDS)
    return [f"참고 글과 {OVERLAP_WORDS}단어 연속 일치({sid}): {hit}"
            for sid, s in sources.items()
            for hit in sorted(mine & shingles(s.get("excerpt", ""), OVERLAP_WORDS))[:1]]


def check_duplicate(text, others):
    fails, mine = [], shingles(text, 3)
    for name, other in others.items():
        theirs = shingles(other, 3)
        if mine and theirs:
            ratio = len(mine & theirs) / min(len(mine), len(theirs))
            if ratio >= DUPLICATE_RATIO:
                fails.append(f"기존 글과 중복 {ratio:.0%}: {name}")
    return fails


def check_affiliate(body, text, links):
    used = [r for r in links if r["주소"] and r["주소"] in html.unescape(body)]
    first = text.splitlines()[0] if text else ""
    if used and not re.search(DISCLOSURE, first):
        return ["첫 줄에 수수료 고지 없음"]
    return []


def probe(url):
    """'정상', '깨짐', '확인 불가' 중 하나. 접속이 막힌 것은 깨진 것으로 보지 않는다."""
    r = subprocess.run(["curl", "-sSL", "-m", "20", "-o", "/dev/null",
                        "-w", "%{http_code}", "--", url], capture_output=True, text=True)
    code = r.stdout.strip()[-3:]
    if r.returncode == 0 and code.startswith("2"):
        return "정상"
    return "깨짐" if code in ("404", "410") else "확인 불가"


def check(draft, others, links, employer=None, probe=probe):
    body = draft["body"]
    text = plain(body) if draft["platform"] == "blogger" else body.strip()
    full = draft.get("title", "") + "\n" + text
    sources = draft["sources"]

    fails = check_numbers(full, draft["claims"], sources)
    fails += check_overlap(full, sources)
    fails += check_duplicate(text, others)
    fails += check_affiliate(body, text, links)
    if m := re.search(FAKE_EXPERIENCE, full):
        fails.append(f"직접 써 본 듯한 표현: {m.group()}")
    if not draft.get("added_value"):
        fails.append("원문에 없는 가치가 적혀 있지 않음")
    if draft["platform"] == "threads" and (n := threads_length(text)) > THREADS_LIMIT:
        fails.append(f"Threads 글자 수 초과: {n}/{THREADS_LIMIT}")

    patterns = dict(SENSITIVE)
    if employer:
        patterns["재직 회사"] = re.escape(employer)
    human = [f"{k}: {m.group()}" for k, p in patterns.items() if (m := re.search(p, full))]

    holds = [] if employer else ["재직 회사 이름이 없어 관련 글인지 거를 수 없음"]
    unopened = [k for k, s in sources.items() if not s.get("opened")]
    if len(sources) - len(unopened) < 2:
        holds.append(f"원문을 열어 본 출처가 2개 미만(미열람 {len(unopened)}/{len(sources)})")
    urls = dict.fromkeys(URL.findall(html.unescape(body)))
    results = {u: probe(u) for u in urls}
    fails += [f"깨진 링크: {u}" for u, r in results.items() if r == "깨짐"]
    if blocked := [u for u, r in results.items() if r == "확인 불가"]:
        holds.append(f"링크 {len(blocked)}/{len(results)}개 접속 확인 불가")

    verdict = "실패" if fails else "사람 확인" if human else "보류" if holds else "통과"
    return {"판정": verdict, "실패": fails, "사람 확인": human, "보류": holds}


def load(path):
    path = Path(path)
    draft = json.loads(path.read_text(encoding="utf-8"))
    draft["body"] = (path.parent / draft["body_file"]).read_text(encoding="utf-8")
    return draft


def main(paths):
    drafts = {str(p): load(p) for p in paths}
    texts = {p: plain(d["body"]) for p, d in drafts.items()}
    for old in (BASE / "published").glob("*"):
        texts[str(old)] = plain(old.read_text(encoding="utf-8"))
    with open(BASE / "links.csv", encoding="utf-8") as f:
        links = list(csv.DictReader(f))
    private = BASE / "private.json"
    employer = json.loads(private.read_text()).get("employer") if private.exists() else None
    ok = True
    for p, d in drafts.items():
        r = check(d, {k: v for k, v in texts.items() if k != p}, links, employer)
        ok &= r["판정"] == "통과"
        print(f"\n[{r['판정']}] {p}")
        for k in ("실패", "사람 확인", "보류"):
            for line in r[k]:
                print(f"  {k}: {line}")
        if d["platform"] == "threads":
            print(f"  글자 수: {threads_length(d['body'].strip())}/{THREADS_LIMIT}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
