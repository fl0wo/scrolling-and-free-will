"""Download the two public datasets into DATA_DIR and check them.  usage: get_data.py DATA_DIR

KuaiRand   https://zenodo.org/records/10439422  (1.2 GB; the licence file inside says CC BY-SA 4.0)
"one sec"  https://osf.io/p4wy6                 (13 MB; the page states no licence, so do not pass the files on)
Files that are already there and match are kept.
"""
import hashlib
import pathlib
import sys
import tarfile
import urllib.request

ROOT = pathlib.Path(sys.argv[1])
ZENODO = "https://zenodo.org/api/records/10439422/files/{}/content"
ARCHIVES = {"KuaiRand-1K.tar.gz": "6b0b9c8222d67fcd4c676218edca3f1f", "KuaiRand-Pure.tar.gz": "0820331067a3784d9691136f772b35a7"}  # md5, from Zenodo
PAUSE = {  # sha256 of the files as downloaded on 26 December 2026
    "main_dataset_beh.csv": ("https://osf.io/download/akq8s/", "22c0328e62157cce5d54e92828955d13fc39e317ad57fa87fad82d6e03e8e6eb"),
    "dataset_exp.csv": ("https://osf.io/download/gxw97/", "f74de08ea9390bb06d0a1030388f0c952693d323b179df08a334b7795b327caa"),
    "dataset_survey.csv": ("https://osf.io/download/56qnv/", "7d227f638011af523c635f799dca384dc31da504fdc151ad9d0929d8c4395935"),
}


def digest(path, kind):
    h = hashlib.new(kind)
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def fetch(url, path, kind, expected):
    if not (path.exists() and digest(path, kind) == expected):
        path.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", path.name)
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-download/1.0"}), timeout=120) as r, open(path, "wb") as f:
            while block := r.read(1 << 20):
                f.write(block)
        if digest(path, kind) != expected:
            raise SystemExit(f"{path} does not match the checksum on record")
    print("ok", path.name)


for name, (url, expected) in PAUSE.items():
    fetch(url, ROOT / "one_sec" / name, "sha256", expected)
for name, expected in ARCHIVES.items():
    folder = ROOT / name.removesuffix(".tar.gz")
    if folder.exists():
        print("ok", folder.name, "(already unpacked)")
        continue
    fetch(ZENODO.format(name), ROOT / name, "md5", expected)
    with tarfile.open(ROOT / name) as t:
        t.extractall(ROOT, filter="data")
