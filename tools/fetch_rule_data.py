"""Fetch the seven published BC5CDR dictionaries used by the CHMM-ALT rules."""

import argparse
import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen


COMMIT = "927804bb359f1fd8de309aa3c535fcee6031873b"
BASE_URL = f"https://raw.githubusercontent.com/BatsResearch/safranchik-aaai20-code/{COMMIT}/data"
DEFAULT_DESTINATION = Path(__file__).resolve().parents[2] / "CHMM-ALT" / "data_constr" / "Dependency"
# GitHub git-tree entries for COMMIT. Each tuple carries byte length and Git blob ID.
DICTIONARIES = {
    "AutoNER_dicts/BC5CDR/dict_core.txt": (67944, "e22286990f7287209f5f0860a101f418624ea0db"),
    "AutoNER_dicts/BC5CDR/dict_full.txt": (122896, "452fd00b1d884b3a1951ae30f194afb4266959eb"),
    "umls/umls_antibiotic.txt": (758587, "b1aa38e7a9a604927df6fdefa3ff5673dc178a4e"),
    "umls/umls_body_part.txt": (32224432, "6bf71e3cea2c3067b1ac27e955ffc7b8d8209bd6"),
    "umls/umls_disease_or_syndrome.txt": (18944413, "2ad0695c9bf5eea98879d5d45495c3af8c782ccb"),
    "umls/umls_element_ion_or_isotope.txt": (436335, "b295c8938af74f41c7f23ba3d2c4dbfae0387392"),
    "umls/umls_organic_chemical.txt": (35930097, "c2956456d19147a450b64a3f4dbdaa39db3c9926"),
}


def verify(path, size, blob_id):
    if path.stat().st_size != size:
        raise ValueError(f"{path}: expected {size} bytes")
    digest = hashlib.sha1(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != blob_id:
        raise ValueError(f"{path}: content differs from upstream Git blob {blob_id}")


def fetch(destination):
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as directory:
        staging = Path(directory)
        missing = []
        for name, (size, blob_id) in DICTIONARIES.items():
            target = destination / name
            if target.exists():
                verify(target, size, blob_id)
                print(f"Verified {name}")
            else:
                temporary = staging / name
                temporary.parent.mkdir(parents=True, exist_ok=True)
                print(f"Downloading {name} ({size:,} bytes)", flush=True)
                with urlopen(f"{BASE_URL}/{name}", timeout=90) as response, temporary.open("wb") as stream:
                    shutil.copyfileobj(response, stream, length=1024 * 1024)
                verify(temporary, size, blob_id)
                missing.append(name)

        for name in missing:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                verify(target, *DICTIONARIES[name])
            else:
                (staging / name).replace(target)
    print(f"All {len(DICTIONARIES)} dictionaries verified in {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION,
                        help="CHMM-ALT Dependency directory")
    args = parser.parse_args()
    try:
        fetch(args.destination)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
