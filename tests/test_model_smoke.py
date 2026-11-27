"""Smoke tests of the model code, on CPU, without data (a few seconds).

The model classes are taken directly from the notebooks, so the tests check the code that produced the results:
  - the shared encoder has 2,325,472 parameters and outputs T = 51 frames of 256 dimensions per 4,000-sample window;
  - the bi-head model outputs T' = 816 frames: one boundary logit and 5 CTC classes (blank, A, C, G, T) per frame;
  - the encoder of notebook 2 (pretraining) loads without change into the model of notebook 3 (fine-tuning);
  - notebooks 3 to 6 share exactly the same model code.

Run:  python -m pytest tests/  (or: python tests/test_model_smoke.py)
"""
import ast
import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"
NB2 = NB_DIR / "notebook2_partition_ssl_pretraining.ipynb"
NB3 = NB_DIR / "notebook3_bihead_finetuning.ipynb"
MODEL_NAMES = {"PreprocessConfig", "EncoderConfig", "ConvFeatureExtractor", "PositionalEncoding", "SharedEncoder",
               "UpsampleDecoder", "BiHeadModel", "infer_t_hires", "VOCAB"}
CHUNK = 4000


def _definitions(nb_path: Path, names) -> Dict[str, str]:
    """Source code of the classes / functions `names` defined in the code cells of a notebook."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    out = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names and node.name not in out:
                out[node.name] = ast.get_source_segment(src, node)
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                    and node.targets[0].id in names and node.targets[0].id not in out:
                out[node.targets[0].id] = ast.get_source_segment(src, node)
    return out


def _namespace(nb_path: Path, names) -> dict:
    ns = {"torch": torch, "nn": nn, "F": F, "np": np, "math": math, "dataclass": dataclass, "field": field,
          "asdict": asdict, "replace": replace, "Tuple": Tuple, "Optional": Optional, "Dict": Dict, "List": List,
          "DEVICE": torch.device("cpu")}
    defs = _definitions(nb_path, names)
    missing = set(names) - set(defs)
    assert not missing, f"{nb_path.name}: definitions not found {missing}"
    order = [n for n in defs if n.isupper()] + [n for n in defs if n.endswith("Config")] + \
        [n for n in defs if not n.isupper() and not n.endswith("Config")]
    for name in order:
        dec = "@dataclass\n" if name.endswith("Config") and not defs[name].lstrip().startswith("@") else ""
        exec(dec + defs[name], ns)
    return ns


def _n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def test_encoder_size_and_frames():
    ns = _namespace(NB2, {"EncoderConfig", "ConvFeatureExtractor", "PositionalEncoding", "SharedEncoder"})
    enc = ns["SharedEncoder"](ns["EncoderConfig"]()).eval()
    assert _n_params(enc) == 2_325_472
    with torch.no_grad():
        x = torch.randn(2, 1, CHUNK)
        frames, pooled = enc(x, pool=False), enc(x)
    assert tuple(frames.shape) == (2, 51, 256)
    assert tuple(pooled.shape) == (2, 256)


def test_bihead_outputs():
    torch.manual_seed(0)
    ns = _namespace(NB3, MODEL_NAMES)
    model = ns["BiHeadModel"](ns["SharedEncoder"](ns["EncoderConfig"]()), 4, True, 24).eval()
    assert ns["infer_t_hires"](model, CHUNK) == 816
    with torch.no_grad():
        out = model(torch.randn(2, 1, CHUNK))
    seg, ctc = out[0], out[1]
    assert tuple(seg.shape) == (2, 816)
    assert tuple(ctc.shape) == (2, 816, 5)
    assert torch.isfinite(seg).all() and torch.isfinite(ctc).all()
    assert round(_n_params(model) / 1e6, 2) == 3.86


def test_pretrained_encoder_loads_into_finetuning_model():
    ns2 = _namespace(NB2, {"EncoderConfig", "ConvFeatureExtractor", "PositionalEncoding", "SharedEncoder"})
    ns3 = _namespace(NB3, MODEL_NAMES)
    state = ns2["SharedEncoder"](ns2["EncoderConfig"]()).state_dict()
    target = ns3["SharedEncoder"](ns3["EncoderConfig"]())
    target.load_state_dict(state, strict=True)


def test_same_model_code_in_notebooks_3_to_6():
    ref = _definitions(NB3, MODEL_NAMES)
    for k in (4, 5, 6):
        other = _definitions(next(NB_DIR.glob(f"notebook{k}_*.ipynb")), MODEL_NAMES)
        assert other == ref, f"notebook {k}: model code differs from notebook 3"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
