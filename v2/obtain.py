"""Download and verify the Beat This! annotations and spectrograms, one collection at a time."""

import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from .compact import compact

ARCHIVES = {
    "beat_this_annotations": "a11e22e5f9aec7b14d8dd92b6251117c",
    "ballroom": "8c2bc5363dd505d9122cbc65af0a58a1",
    "beatles": "f9e04136199887a0f6a7db71fd71c09e",
    "candombe": "6c30e2114f358e543a7decf955b28c0c",
    "filosax": "839deac5549836974ce1484217931cc8",
    "groove_midi": "27838e54859ed41d596dc9dcdeeb483c",
    "gtzan": "39a7dfe6a6b0a5279a94d770506db879",
    "guitarset": "2bd210bf3e994065641410f2c0bb00fe",
    "hainsworth": "78b4736564cb03faeb00544571cbf807",
    "harmonix": "16822b45ecb82caa94163e1608d9990a",
    "hjdb": "8d1b27d6dd45e095f29ddd5c66f1520c",
    "jaah": "11ad4cb5f8bd5f9ece09812cfcd17a92",
    "rwc": "2584073979b766a9537a74c0bf98d8b9",
    "simac": "4d760af6b8b576334cbb6faa711e7888",
    "smc": "32c2640f854ba29fb86be9ac6b84532f",
    "tapcorrect": "60cf19ed281eabf6cca96f1412cf3fbb",
}


def fetch(name, path):
    expected = ARCHIVES[name]
    if not path.exists():
        temp = path.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "-fL",
                "--retry",
                "4",
                "-C",
                "-",
                "-o",
                str(temp),
                f"https://zenodo.org/api/records/13922116/files/{name}.zip/content",
            ],
            check=True,
        )
        temp.rename(path)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != expected:
            raise ValueError(f"Unexpected digest for {path}. Remove it before retrying.")


def main():
    fetch("beat_this_annotations", Path("ann.zip"))
    for name in sys.argv[1:] or list(ARCHIVES)[1:]:
        archive = Path(name + ".zip")
        features = Path(name + ".npz")
        fetch(name, archive)
        with zipfile.ZipFile(archive) as z, z.open(features.name) as src, features.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        compact(name)
        features.unlink()


if __name__ == "__main__":
    main()
