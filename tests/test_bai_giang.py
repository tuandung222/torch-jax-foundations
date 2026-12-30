"""Đoạn code nào trong bài cũng chạy được, và kết quả in trong bài là kết quả thật."""

import re
import textwrap
from pathlib import Path

import pytest
from dien_ket_qua import run

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PAGES = sorted(DOCS.rglob("*.md"))
LESSONS = [p for p in PAGES if p.parent.name[0] in "abcd" and p.parent != DOCS]
CODE = re.compile(r"^( *)```python\n(.*?)^\1```(?:\n\n\1```text\n(.*?)^\1```)?", re.S | re.M)
NUMBER = re.compile(r"-?\d+\.\d*(?:e[+-]?\d+)?")
AVOID = (
    "hậu nghiệm|tiên nghiệm|hợp lý cực đại|tất định|đồ chơi|góc nhìn|hiệu dụng|sụp đổ|"
    r"đẳng cự|khớp|trình diễn dịch|căng thẳng tensor|\bbịa"
)


def blocks():
    for page in PAGES:
        for i, (_, code, shown) in enumerate(CODE.findall(page.read_text())):
            if "--8<" not in code:
                yield pytest.param(code, shown, id=f"{page.parent.name}-{page.stem}-{i}")


@pytest.mark.parametrize("code, shown", list(blocks()))
def test_code_chay_va_in_dung(code, shown):
    out = run(textwrap.dedent(code))
    comment = re.search(r"^ *print\(.*\)  # (.+)$\s*\Z", code, re.M)
    if not shown and comment and code.count("print(") == 1:
        shown = comment[1]
        if out.count("\n") != 1 or not NUMBER.search(shown + "."):
            return
    if shown:  # số thực được lệch chút ít giữa các loại máy, phần chữ thì không
        assert "".join(NUMBER.sub("#", out).split()) == "".join(NUMBER.sub("#", shown).split())
        ours, theirs = (list(map(float, NUMBER.findall(text))) for text in (out, shown))
        assert ours == pytest.approx(theirs, rel=1e-4, abs=1e-6)


def test_bai_nao_cung_du_cac_phan():
    for page in LESSONS:
        text = page.read_text()
        for part in (
            '!!! abstract "Học xong bài này"',
            '!!! abstract "Nếu chỉ nhớ ba điều"',
            "Câu hỏi phỏng vấn",
            "Bài tập",
        ):
            assert part in text, f"{page.name}: thiếu {part}"
        exercises = re.findall(r"^\d\. \*\*\((?:Cơ bản|Trung bình|Khó)\)\*\*", text, re.M)
        answers = text.split("Bài tập\n")[-1].count('??? success "Lời giải"')
        assert len(exercises) == answers and answers in (2, 3), page.name


def test_moi_trang_deu_co_trong_muc_luc():
    listed = set(re.findall(r": ([\w/.-]+\.md)$", (ROOT / "mkdocs.yml").read_text(), re.M))
    assert listed == {str(p.relative_to(DOCS)) for p in PAGES}


def test_kata_trong_bai_ton_tai():
    pattern = r"^(?:def|class) (kata_\d\d_\w+)"
    names = set(re.findall(pattern, (ROOT / "katas/bai_lam.py").read_text(), re.M))
    solved = set(re.findall(pattern, (ROOT / "katas/solutions/bai_mau.py").read_text(), re.M))
    mentioned = {n for p in PAGES for n in re.findall(r"`(kata_\d+_\w+)`", p.read_text())}
    assert names == solved == mentioned and len(names) == 15


def test_ngan_hang_cau_hoi_danh_so_lien_tuc():
    text = (DOCS / "e-phong-van/01-cau-hoi-nhanh.md").read_text()
    numbers = list(map(int, re.findall(r'^\?\?\? question "(\d+)\.', text, re.M)))
    assert numbers == list(range(1, 56))


def test_quy_uoc_van_phong():
    for page in [*PAGES, ROOT / "README.X.md"]:
        text = page.read_text()
        assert "\u2014" not in text, f"{page.name}: có gạch ngang dài"
        assert not re.search(r"\btôi\b", text, re.I), f"{page.name}: xưng tôi"
        assert not re.search(r"^#+ .*\$", text, re.M), f"{page.name}: mục lục không hiện công thức"
        found = re.search(AVOID, text, re.I)
        assert not found, f"{page.name}: '{found and found.group()}'"


def test_cong_thuc_khong_mat_ky_tu_khi_chuyen_trang():
    """MathJax chỉ tạo CSS cho ký tự nó đã gặp, navigation.instant làm CSS đó không cập nhật."""
    features = re.search(r"^  features: \[(.+)\]$", (ROOT / "mkdocs.yml").read_text(), re.M)[1]
    assert "navigation.instant" not in features


def test_khong_dat_chu_co_dau_o_chi_so():
    """MathJax chừa sai khoảng trống cho chữ có dấu ở cỡ nhỏ (chỉ số trên, chỉ số dưới)."""
    script = re.compile(r"[_^]\{[^}]*\\text\{[^}]*[À-ỹ]")
    assert [page.name for page in PAGES if script.search(page.read_text())] == []
