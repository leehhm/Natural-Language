"""Prepare the Windows NVIDIA GPU and BC5CDR rule environments for steps 10 and 11."""

import argparse
from pathlib import Path
import struct
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CUDA_INDEX = "https://download.pytorch.org/whl/cu128"


def prepare_environment(name, launcher, version):
    folder = ROOT / name
    python = folder / "Scripts" / "python.exe"
    if not python.is_file():
        subprocess.run([*launcher, "-m", "venv", folder], check=True)
    check = ("import sys, struct; "
             f"sys.exit(0 if sys.version_info[:2] == {version!r} and struct.calcsize('P') == 8 "
             f"else 'Expected 64-bit Python {version[0]}.{version[1]} for {name}')")
    subprocess.run([python, "-c", check], check=True)
    return python


def setup(index_url):
    gpu = prepare_environment(".venv-gpu", [sys.executable], (3, 11))
    # The explicit probe exit code distinguishes a missing CUDA build from a broken import.
    probe = ("import sys, importlib.util\n"
             "if importlib.util.find_spec('torch') is None: sys.exit(10)\n"
             "import torch\n"
             "sys.exit(0 if torch.version.cuda else 10)\n")
    has_cuda_build = subprocess.run([gpu, "-c", probe], check=False)
    if has_cuda_build.returncode == 10:
        subprocess.run([gpu, "-m", "pip", "install", "--force-reinstall", "--index-url", index_url,
                        "torch==2.11.0"], check=True)
    else:
        has_cuda_build.check_returncode()

    check_gpu = ("import sys, torch\n"
                 "if not torch.cuda.is_available(): sys.exit('CUDA unavailable. Check the NVIDIA GPU and driver.')\n"
                 "print(torch.__version__, torch.cuda.get_device_name(0), flush=True)\n"
                 "assert (torch.ones(1, device='cuda') + 1).item() == 2\n")
    subprocess.run([gpu, "-c", check_gpu], check=True)
    subprocess.run([gpu, "-m", "pip", "install", "-r", ROOT / "requirements-chmm.txt"], check=True)
    subprocess.run([gpu, "-c", check_gpu], check=True)

    rules = prepare_environment(".venv-rules", ["py", "-3.9"], (3, 9))
    subprocess.run([rules, "-m", "pip", "install", "-r", ROOT / "requirements-rules.txt"], check=True)
    check_rules = (
        "import sys, nltk, spacy\n"
        "from pathlib import Path\n"
        "from tokenizations import get_alignments\n"
        "nltk.download('punkt_tab', download_dir=str(Path(sys.prefix) / 'nltk_data'), raise_on_error=True)\n"
        "words = nltk.word_tokenize('A short sentence.')\n"
        "nlp = spacy.load('en_core_web_sm')\n"
        "assert get_alignments(words, [t.text for t in nlp('A short sentence.')])[0] == [[0], [1], [2], [3]]\n"
    )
    subprocess.run([rules, "-X", "utf8", "-c", check_rules], check=True)
    subprocess.run([gpu, ROOT / "tools" / "fetch_rule_data.py"], check=True)
    print(f"GPU Python: {gpu}\nRule Python: {rules}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch-index-url", default=CUDA_INDEX,
                        help="official PyTorch CUDA wheel index matching the NVIDIA driver (default: cu128)")
    args = parser.parse_args()
    if sys.platform != "win32" or sys.version_info[:2] != (3, 11) or struct.calcsize("P") != 8:
        parser.error("run this Windows setup with 64-bit Python 3.11: py -3.11 tools\\setup_gpu.py")
    try:
        setup(args.torch_index_url)
    except (OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Setup failed: {error}\n")


if __name__ == "__main__":
    main()
