"""
PDF / TXT 폴더 -> chunk 단위 JSONL 변환 (chromaDB_build.py 의 입력 만들기)

  - 폴더 안의 *.pdf, *.txt 를 모두 읽어서, 파일마다 같은 이름의 .jsonl 을 만듭니다.
  - JSONL '한 줄 = 한 chunk' 이므로, chromaDB_build.py 를 그대로 쓰면 됩니다.
  - 파일 이름에 'FAQ' 가 들어 있으면 'Q&A 1개 = chunk 1개' 로 자르고,
    그 외 문서는 글자 수 기준(기본 450자, 겹침 100자)으로 자릅니다.
  - 각 chunk 본문 맨 앞에 [문서명] 을 붙여서, 정책이 여러 개여도 검색이 헷갈리지 않게 합니다.

사용:
  python make_jsonl.py --in "./data" --out "./jsonl"
  python make_jsonl.py --in "./data" --out "./jsonl" --max-chars 400 --overlap 80

설치:
  pip install pypdf
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

MAX_CHARS = 450      # ko-sroberta 의 max_length(512 토큰) 안에 넉넉히 들어가는 크기
OVERLAP = 100        # 앞 chunk 의 끝부분을 다음 chunk 앞에 겹쳐서 문맥이 끊기지 않게 함


# =========================
# 1) 파일 읽기
# =========================
def read_pdf(path: Path) -> list[tuple[int, str]]:
    """PDF -> [(페이지번호, 텍스트), ...]"""
    from pypdf import PdfReader   # 표로 된 Q/A 도 읽는 순서가 깔끔해서 pdfplumber 대신 사용

    reader = PdfReader(str(path))
    return [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, start=1)]


def read_txt(path: Path) -> tuple[dict, list[tuple[int, str]]]:
    """TXT -> (머리말 메타데이터, [(1, 본문)])
    '[출처] ...', '[주소] ...', '[게시일] ...' 같은 머리말 줄은 메타데이터로 뺀다."""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp949"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("utf-8", errors="replace")

    key_map = {"출처": "origin", "주소": "url", "게시일": "posted_date", "저장일": "saved_date"}
    meta, body = {}, []
    for line in text.splitlines():
        m = re.match(r"^\s*\[(출처|주소|게시일|저장일)\]\s*(.+)$", line)
        if m:
            meta[key_map[m.group(1)]] = m.group(2).strip()
        else:
            body.append(line)
    return meta, [(1, "\n".join(body))]


# =========================
# 2) 정리(cleaning)
# =========================
PAGE_NO = re.compile(r"^\s*(-\s*\d+\s*-|\d+\s*/\s*\d+|\d+)\s*$")   # "- 3 -", "3/9", "17"


def clean_pages(pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """쪽번호 줄, 매 페이지 반복되는 머리글/바닥글, 빈 줄 제거"""
    # 여러 페이지에 똑같이 반복되는 짧은 줄 = 머리글/바닥글로 보고 제거
    # ("26 2026년 2차 ... 모집공고" 처럼 쪽번호가 붙은 머리글도 잡기 위해 앞뒤 숫자를 떼고 센다)
    def key(line):
        return re.sub(r"^\d+\s+|\s+\d+$", "", re.sub(r"\s+", " ", line).strip())

    counter = Counter()
    for _, text in pages:
        for k in set(key(l) for l in text.splitlines()):
            if 8 <= len(k) <= 60:      # 'A' 같은 짧은 표시는 머리글로 보지 않음
                counter[k] += 1
    n = len(pages)
    repeated = {k for k, c in counter.items() if n >= 4 and c >= max(3, n * 0.3)}

    out = []
    for no, text in pages:
        lines = []
        for line in text.splitlines():
            s = re.sub(r"\s+", " ", line).strip()
            if not s or PAGE_NO.match(s) or key(s) in repeated:
                continue
            lines.append(s)
        out.append((no, "\n".join(lines)))
    return out


# =========================
# 3) chunking
# =========================
def chunk_by_length(pages, max_chars=MAX_CHARS, overlap=OVERLAP):
    """줄 단위로 이어 붙이다가 max_chars 를 넘으면 자른다. -> [(시작쪽, 끝쪽, 본문)]"""
    lines = [(no, l) for no, text in pages for l in text.splitlines() if l.strip()]
    chunks, cur, cur_len = [], [], 0

    def flush():
        if cur:
            chunks.append((cur[0][0], cur[-1][0], "\n".join(l for _, l in cur)))

    for no, line in lines:
        # 한 줄 자체가 너무 긴 경우(표가 한 줄로 뽑힌 경우 등) 강제로 쪼갠다
        pieces = [line[i:i + max_chars] for i in range(0, len(line), max_chars)] or [line]
        for piece in pieces:
            if cur and cur_len + len(piece) > max_chars:
                flush()
                # 겹침: 직전 chunk 의 마지막 몇 줄을 다음 chunk 앞에 남긴다
                keep, keep_len = [], 0
                for item in reversed(cur):
                    if keep_len + len(item[1]) > overlap:
                        break
                    keep.insert(0, item)
                    keep_len += len(item[1])
                cur, cur_len = keep, keep_len
            cur.append((no, piece))
            cur_len += len(piece)
    flush()
    return chunks


FAQ_Q = re.compile(r"Q(\d{1,3})\s+(?!\.)")          # 본문의 "Q12 질문..." (목차는 "Q12." 형태라 제외)
FAQ_SECTION = re.compile(r"\S*\s*관련\s*Q&A|기타문의\s*Q&A")


def chunk_faq(pages, max_chars=MAX_CHARS):
    """FAQ: 'Q번호 질문 ... A 답변' 을 하나의 chunk 로. -> [(쪽, 쪽, 본문, 질문번호)]"""
    # 페이지 경계를 기억하면서 전체를 하나로 이어 붙인다
    full, page_at = "", []
    for no, text in pages:
        page_at.append((len(full), no))
        full += text + "\n"

    def page_of(pos):
        p = page_at[0][1]
        for start, no in page_at:
            if start <= pos:
                p = no
        return p

    # 답변 표시("A")가 실제로 뒤따르는 Q 만 본문 Q&A 로 인정 (목차 줄은 버림)
    matches = [m for m in FAQ_Q.finditer(full)]
    chunks = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full)
        block = full[m.start():end]
        if not re.search(r"\nA\s", block[:400]):
            continue
        block = FAQ_SECTION.sub("", block)
        block = re.sub(r"\nA\s", "\nA: ", block, count=1)
        block = re.sub(r"\s*\n\s*", " ", block).strip()
        block = re.sub(r"^Q(\d+)\s+", r"Q\1. ", block)
        p1, p2, qno = page_of(m.start()), page_of(end - 1), int(m.group(1))

        # 답변이 너무 길면 '질문 + 답변 일부' 로 나눠서 512 토큰 제한에 걸리지 않게 한다
        if len(block) <= max_chars * 1.3 or "A: " not in block:
            chunks.append((p1, p2, block, qno))
        else:
            question, answer = block.split("A: ", 1)
            parts = re.split(r"(?<=[.다])\s+|\s+(?=[◦※①②③④⑤]|\d\) )", answer)
            buf = ""
            for part in parts:
                if buf and len(question) + len(buf) + len(part) > max_chars:
                    chunks.append((p1, p2, f"{question}A: {buf.strip()}", qno))
                    buf = ""
                buf += part + " "
            if buf.strip():
                chunks.append((p1, p2, f"{question}A: {buf.strip()}", qno))
    return chunks


# =========================
# 4) 변환 실행
# =========================
def doc_title_from(path: Path) -> str:
    """'03_서울청년월세지원_FAQ.pdf' -> '서울청년월세지원 FAQ'"""
    name = re.sub(r"^\d+[_\-\s]*", "", path.stem)
    return name.replace("_", " ").strip()


def convert_file(path: Path, out_dir: Path, max_chars: int, overlap: int) -> int:
    ext = path.suffix.lower()
    base_meta = {}
    if ext == ".pdf":
        pages = read_pdf(path)
    else:
        base_meta, pages = read_txt(path)
    pages = clean_pages(pages)

    title = doc_title_from(path)
    is_faq = "faq" in path.stem.lower()

    records = []
    if is_faq:
        for p1, p2, body, qno in chunk_faq(pages, max_chars):
            records.append({"text": f"[{title}] {body}", "page": p1, "page_end": p2,
                            "chunk_type": "faq", "faq_no": qno})
        if not records:          # Q&A 패턴을 못 찾으면 일반 방식으로
            is_faq = False
    if not is_faq:
        for p1, p2, body in chunk_by_length(pages, max_chars, overlap):
            records.append({"text": f"[{title}] {body}", "page": p1, "page_end": p2,
                            "chunk_type": "text"})

    out_path = out_dir / f"{path.stem}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for i, r in enumerate(records, start=1):
            row = {"id": f"{path.stem}-{i:04d}", "doc_title": title, "source": path.name,
                   **base_meta, **r}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    lens = [len(r["text"]) for r in records] or [0]
    print(f"  {path.name}: {len(records)} chunks "
          f"({'FAQ' if is_faq else '길이 기준'}, 평균 {sum(lens) // len(lens)}자, 최대 {max(lens)}자)"
          f"  ->  {out_path.name}")
    return len(records)


def main():
    ap = argparse.ArgumentParser(description="PDF/TXT -> JSONL(라인 단위 chunk)")
    ap.add_argument("--in", dest="src", required=True, help="PDF/TXT 가 있는 폴더")
    ap.add_argument("--out", dest="dst", default="./jsonl", help="JSONL 을 저장할 폴더 (기본: ./jsonl)")
    ap.add_argument("--max-chars", type=int, default=MAX_CHARS, help=f"chunk 최대 글자 수 (기본 {MAX_CHARS})")
    ap.add_argument("--overlap", type=int, default=OVERLAP, help=f"chunk 겹침 글자 수 (기본 {OVERLAP})")
    a = ap.parse_args()

    src, dst = Path(a.src), Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".pdf", ".txt"))
    if not files:
        raise SystemExit(f"[오류] {src} 에 pdf/txt 파일이 없습니다.")

    print(f"[변환] {src}  ->  {dst}")
    total = sum(convert_file(p, dst, a.max_chars, a.overlap) for p in files)
    print(f"\n완료: 파일 {len(files)}개, chunk {total:,}개")


if __name__ == "__main__":
    main()
