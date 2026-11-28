from . import samplers
from .artreveal import ArtRevealPipeline
import importlib as _il
import pkgutil as _pk
# Add-on modules register their pipeline classes in a `_registry_<module>.py` file (PIPELINES = {class name: submodule}),
# so a build without a module simply has no such file.
for _m in _pk.iter_modules(__path__):
    if _m.name.startswith('_registry_'):
        for _n, _s in _il.import_module(f'.{_m.name}', __name__).PIPELINES.items():
            globals()[_n] = getattr(_il.import_module(f'.{_s}', __name__), _n)


def from_pretrained(path: str):
    """Load a pipeline from a local folder or a Hugging Face repo with a config.json (or pipeline.json)."""
    import os
    import json
    local = [f"{path}/{n}" for n in ("config.json", "pipeline.json") if os.path.exists(f"{path}/{n}")]
    if local:
        config_file = local[0]
    else:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError
        try:
            config_file = hf_hub_download(path, "config.json")
        except EntryNotFoundError:
            config_file = hf_hub_download(path, "pipeline.json")
    with open(config_file, 'r') as f:
        config = json.load(f)
    return globals()[config['name']].from_pretrained(path)
