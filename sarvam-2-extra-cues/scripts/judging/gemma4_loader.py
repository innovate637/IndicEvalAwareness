"""Load the paper's Gemma-4-31B judge with vLLM 0.26 + transformers 5.23.

Imported by judge_a1.py. transformers 5.23 changed how Gemma-4's config is stored;
allow_per_layer_globals() gives vLLM the config layout it expects.
"""
import json, os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "phase3"))
import judge as J  # noqa: E402

LOCAL_MODEL = os.path.join(os.environ["HF_HUB_CACHE"], "models--google--gemma-4-31B-it",
                           "snapshots", J.MODEL_REVISION)


def allow_per_layer_globals(cfg):
    """Give vLLM 0.26 the flat Gemma-4 config it was written for.

    transformers 5.23 loads Gemma-4 as a 'heterogeneous' per-layer config: it folds
    global_head_dim (512) and num_global_key_value_heads (4) into per-layer values,
    removes them as top-level keys, and refuses global reads of head_dim and
    num_key_value_heads. vLLM's gemma4.py reads getattr(config, "global_head_dim",
    config.head_dim) and silently falls back to 256 when the key is missing (job 23809:
    512-vs-256 weight mismatch). So: allow the global reads (they return the stored
    config.json values) and put back every config.json key the loader dropped. The
    original judge run used transformers 5.14.1, which kept the flat form.
    """
    raw = json.load(open(os.path.join(LOCAL_MODEL, "config.json")))
    def fix(c, raw_part):
        try:
            c.allow_global_per_layer_attribute_access = True
        except Exception:
            pass
        for k, v in raw_part.items():
            if isinstance(v, dict) and k.endswith("_config"):
                sub = c.__dict__.get(k)
                if sub is not None:
                    fix(sub, v)
            elif k not in c.__dict__ and not hasattr(c, k):
                setattr(c, k, v)
    if getattr(cfg, "model_type", None) == raw.get("model_type"):
        fix(cfg, raw)
    return cfg
