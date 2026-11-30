"""Download or open the six checksum-pinned Figshare version 8 assets locally."""
import hashlib
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

DOI = "10.6084/m9.figshare.1512427.v8"
# Filename, Figshare file ID, bytes, publisher-computed MD5.
FILES = (
    ("README 2024.txt", 51340418, 3303, "4188f7c30957e9673c3611613071bd6e"),
    ("cvind.mat", 7005344, 5736, "5ea82eb3212c9fcb84290ccf0beb486d"),
    ("brainTumorDataPublic_1-766.zip", 3381290, 214401279, "74b949ad33f042e6e103523091cd1428"),
    ("brainTumorDataPublic_767-1532.zip", 3381296, 217848429, "7e8a875500d2c8a346f270538e29890e"),
    ("brainTumorDataPublic_1533-2298.zip", 3381293, 215563856, "8227bf6080cb71f15a88be8d25c79ae7"),
    ("brainTumorDataPublic_2299-3064.zip", 3381302, 231679762, "b378a80d6174e5317d59eb28430c6652"),
)

def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()

def check(path, size, md5):
    if not path.is_file() or path.stat().st_size != size or digest(path, "md5") != md5:
        raise ValueError(f"Missing or incorrect official file: {path.name}")

def obtain(raw, download=False):
    raw.mkdir(parents=True, exist_ok=True)
    for name, file_id, size, md5 in FILES:
        path = raw / name
        if download and not path.exists():
            with NamedTemporaryFile(dir=raw, delete=False, suffix=".part") as temp:
                partial = Path(temp.name)
            try:
                with urlopen(f"https://ndownloader.figshare.com/files/{file_id}", timeout=60) as source, partial.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
                check(partial, size, md5)
                partial.replace(path)
            finally:
                partial.unlink(missing_ok=True)
        check(path, size, md5)
    readme = " ".join((raw / FILES[0][0]).read_text(encoding="utf-8-sig", errors="replace").lower().split())
    for term in ("cjdata.pid", "1 for meningioma", "2 for glioma", "3 for pituitary"):
        if term not in readme:
            raise ValueError("Publisher README schema confirmation failed")

def records(raw):
    """Read original .mat bytes by numeric index; exclude publisher CV and OS sidecars."""
    import io
    numbers = set()
    for name, *_ in FILES[2:]:
        with ZipFile(raw / name) as archive:
            for item in sorted(archive.infolist(), key=lambda x: x.filename):
                base = Path(item.filename).name
                if not re.fullmatch(r"[1-9]\d*\.mat", base):
                    continue
                index = int(base[:-4])
                if index in numbers:
                    raise ValueError("Repeated slice filename in official archives")
                numbers.add(index)
                yield base, io.BytesIO(archive.read(item))
    if numbers != set(range(1, 3065)):
        raise ValueError("Official slice inventory does not match 1..3064")
