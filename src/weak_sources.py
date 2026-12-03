"""Run the BC5CDR release's WISER labeling functions in their own interpreter."""

import ast
import copy
import json
import logging
import os
from pathlib import Path
import random
import subprocess
import sys
from typing import List, Optional


def _load_definitions(path, names, namespace):
    # The release imports AllenNLP/ELMo and training code for other datasets at
    # module import time. BC5CDR uses only these original, self-contained bodies.
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                 and node.name in names]
    missing = set(names) - {node.name for node in tree.body}
    if missing:
        raise ValueError(f"{path} lacks required BC5CDR definitions: {sorted(missing)}")
    exec(compile(tree, str(path), "exec"), namespace)


class _Document(dict):
    # WISER stores rule votes via the AllenNLP Instance.add_field interface.
    def add_field(self, key, value):
        self[key] = value


class _Reader:
    def __init__(self):
        import spacy
        from spacy.tokenizer import Tokenizer
        from spacy.util import compile_infix_regex, compile_prefix_regex, compile_suffix_regex

        self.nlp = spacy.load("en_core_web_sm")
        # Same tokenizer patterns and arguments as upstream CDRDatasetReader.
        defaults = self.nlp.Defaults
        self.nlp.tokenizer = Tokenizer(
            self.nlp.vocab,
            prefix_search=compile_prefix_regex([*defaults.prefixes, r"['\(\[]"]).search,
            suffix_search=compile_suffix_regex([*defaults.suffixes, r"[\.\+\)\]]"]).search,
            infix_finditer=compile_infix_regex([*defaults.infixes, r"-", r"[/+=\(\)\[\]]"]).finditer,
            token_match=self.nlp.tokenizer.token_match,
        )

    def get_tokenizer(self):
        return self.nlp.tokenizer


def _annotate(texts, sources, upstream_dir, reader, word_tokenize, get_alignments, seed):
    src = Path(upstream_dir) / "data_constr" / "src"
    rng = random.Random(seed)
    env = {"__name__": "bc5cdr_rules", "List": List, "Optional": Optional,
           "copy": copy, "random": rng, "logger": logging.getLogger(__name__),
           "word_tokenize": word_tokenize, "get_alignments": get_alignments,
           "tqdm": lambda iterable, **kwargs: iterable}
    _load_definitions(src / "wiser" / "rules" / "rules.py", {"TaggingRule", "LinkingRule", "DictionaryMatcher"}, env)
    _load_definitions(src / "wiser_annotator.py", {"bc5cdr_annotators"}, env)
    _load_definitions(src / "data.py", {"formalize_bio", "label_to_span", "span_to_label", "respan",
                                        "annotate_sent_with_wiser_allennlp", "linking_to_tagging_annos"}, env)
    docs = []
    for text in texts:
        tokens = list(reader.nlp(text))
        # The conversion function also returns a gold column. An empty/O
        # placeholder satisfies that interface and its return value is discarded.
        docs.append(_Document(tokens=tokens, tags=["O"] * len(tokens)))
    env["bc5cdr_annotators"](docs, reader)
    rows = []
    for i, (text, doc) in enumerate(zip(texts, docs)):
        tokens, _, tagging, linking = env["annotate_sent_with_wiser_allennlp"]([text], [doc])
        # Link-type ties are resolved per sentence, independent of batch order.
        rng.seed(seed)
        links = env["linking_to_tagging_annos"](tagging, linking)[0]
        annotations = {f"tag-{name}": spans for name, spans in tagging[0].items()}
        annotations.update({f"link-{name}": spans for name, spans in links.items()})
        if set(annotations) != set(sources) or len(sources) != len(annotations):
            raise ValueError("BC5CDR rules and frozen training sources differ")
        weak_spans = []
        for name in sources:
            bio = env["span_to_label"](tokens[0], annotations[name])
            spans = env["label_to_span"](bio)
            weak_spans.append([[start, end, kind] for (start, end), kind in spans.items()])
        rows.append({"id": f"new:{i}", "text": text, "tokens": tokens[0], "weak_spans": weak_spans})
    return rows


def annotate_texts(texts, sources, upstream_dir, *, rules_python=None, seed=42):
    script = Path(__file__).resolve()
    upstream = Path(upstream_dir).resolve()
    cwd = upstream / "data_constr" / "BC5CDR"
    if not cwd.is_dir():
        raise FileNotFoundError(f"missing {cwd}; set --upstream-dir to the CHMM-ALT checkout")
    # Resolve the executable before switching the child process's working directory.
    default_python = (script.parents[1] / ".venv-rules" /
                      ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    executable = Path(rules_python).resolve() if rules_python else default_python
    if not executable.is_file():
        raise FileNotFoundError(f"missing rules Python {executable}; prepare the rules environment or set --rules-python")
    payload = {"texts": texts, "sources": sources, "seed": seed}
    result = subprocess.run([str(executable), "-B", "-X", "utf8", str(script), str(upstream)], cwd=cwd,
                            input=json.dumps(payload), text=True, encoding="utf-8", capture_output=True,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONHASHSEED": str(seed)})
    if result.returncode:
        raise ValueError(f"BC5CDR weak-label generation failed:\n{result.stderr.strip()}")
    return json.loads(result.stdout)


if __name__ == "__main__":
    from nltk.tokenize import word_tokenize
    from tokenizations import get_alignments

    request = json.load(sys.stdin)
    annotations = _annotate(request["texts"], request["sources"], Path(sys.argv[1]), _Reader(),
                            word_tokenize, get_alignments, request["seed"])
    print(json.dumps(annotations))
