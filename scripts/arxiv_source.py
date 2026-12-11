"""Pack just the manuscript and figure, with stable archive metadata."""
import gzip
import tarfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
dest = root / "build" / "ccf-profiles-arxiv.tar.gz"
dest.parent.mkdir(exist_ok=True)
with dest.open("wb") as out, gzip.GzipFile(fileobj=out, filename="", mode="wb", mtime=0) as gz:
    with tarfile.open(fileobj=gz, mode="w") as tar:
        for name in ("main.tex", "profiles.pdf"):
            path = root / "paper" / name
            info = tarfile.TarInfo(name)
            info.size = path.stat().st_size
            with path.open("rb") as source:
                tar.addfile(info, source)
print(dest)
