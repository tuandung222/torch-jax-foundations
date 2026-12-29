"""Chạy từng khối ```python và điền kết quả vào khối ```text đứng ngay sau nó.

Chạy: ``uv run python scripts/dien_ket_qua.py docs/a-dao-ham/01-do-thi.md`` (bỏ trống thì làm hết).
"""

import contextlib
import io
import itertools
import re
import subprocess
import sys
import tempfile
from pathlib import Path

COUNT = itertools.count()
OWN_PROCESS = ("jax_num_cpu_devices", "mp.spawn")  # phải đặt trước khi thư viện khởi động
BLOCK = re.compile(r"^```python\n(.*?)^```\n\n```text\n(.*?)^```", re.S | re.M)


def clean(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.rstrip().splitlines()) + "\n"


def run(code: str) -> str:
    """Tên file riêng cho mỗi khối: Dynamo nhớ shape động theo (file, dòng, tên hàm)."""
    if any(word in code for word in OWN_PROCESS):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder, "khoi.py")
            file.write_text(code)
            done = subprocess.run([sys.executable, file], capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(done.stderr)
        return clean(done.stdout)
    out, name = io.StringIO(), f"<khối {next(COUNT)}>"
    with contextlib.redirect_stdout(out):
        exec(compile(code, name, "exec"), {"__name__": "__main__"})
    return clean(out.getvalue())


if __name__ == "__main__":
    pages = [Path(p) for p in sys.argv[1:]] or sorted(Path("docs").rglob("*.md"))
    for page in pages:
        text = page.read_text()

        def fill(m):
            return f"```python\n{m[1]}```\n\n```text\n{run(m[1])}```"

        new = BLOCK.sub(fill, text)
        if new != text:
            page.write_text(new)
            print("đã điền", page)
