import importlib
import pkgutil

__attributes = {
    'SparseStructureEncoder': 'sparse_structure_vae',
    'SparseStructureDecoder': 'sparse_structure_vae',

    'SparseStructureFlowModel': 'sparse_structure_flow',
    'PartSSFlowModel': 'ss_flow',
    'ElasticPartSSFlowModel': 'ss_flow',

    'SLatEncoder': 'structured_latent_vae',
    'SLatGaussianDecoder': 'structured_latent_vae',
    'SLatRadianceFieldDecoder': 'structured_latent_vae',
    'SLatMeshDecoder': 'structured_latent_vae',
    'ElasticSLatEncoder': 'structured_latent_vae',
    'ElasticSLatGaussianDecoder': 'structured_latent_vae',
    'ElasticSLatRadianceFieldDecoder': 'structured_latent_vae',
    'ElasticSLatMeshDecoder': 'structured_latent_vae',

    'SLatFlowModel': 'structured_latent_flow',
    'ElasticSLatFlowModel': 'structured_latent_flow',
    'PartSLatFlowModel': 'slat_flow',
    'ElasticPartSLatFlowModel': 'slat_flow',

    'ArticulationHead': 'articulation_head',
}

# Add-on modules register their model classes in a `_registry_<module>.py` file next to this one (ATTRIBUTES, same
# format as above), so a build without a module simply has no such file.
for _m in pkgutil.iter_modules(__path__):
    if _m.name.startswith('_registry_'):
        __attributes.update(importlib.import_module(f'.{_m.name}', __name__).ATTRIBUTES)

__submodules = []

__all__ = list(__attributes.keys()) + __submodules

def __getattr__(name):
    if name not in globals():
        if name in __attributes:
            module_name = __attributes[name]
            module = importlib.import_module(f".{module_name}", __name__)
            globals()[name] = getattr(module, name)
        elif name in __submodules:
            module = importlib.import_module(f".{name}", __name__)
            globals()[name] = module
        else:
            raise AttributeError(f"module {__name__} has no attribute {name} (a model class of a module that is not part of "
                                 f"this installation?)")
    return globals()[name]


def from_pretrained(path: str, **kwargs):
    """
    Load a model from a pretrained checkpoint.

    Args:
        path: The path to the checkpoint. Can be either local path or a Hugging Face model name.
              NOTE: config file and model file should take the name f'{path}.json' and f'{path}.safetensors' respectively.
        **kwargs: Additional arguments for the model constructor.
    """
    import os
    import json
    from safetensors.torch import load_file
    is_local = os.path.exists(f"{path}.json") and os.path.exists(f"{path}.safetensors")

    if is_local:
        config_file = f"{path}.json"
        model_file = f"{path}.safetensors"
    else:
        from huggingface_hub import hf_hub_download
        path_parts = path.split('/')
        repo_id = f'{path_parts[0]}/{path_parts[1]}'
        model_name = '/'.join(path_parts[2:])
        config_file = hf_hub_download(repo_id, f"{model_name}.json")
        model_file = hf_hub_download(repo_id, f"{model_name}.safetensors")

    with open(config_file, 'r') as f:
        config = json.load(f)
    model = __getattr__(config['name'])(**config['args'], **kwargs)
    model.load_state_dict(load_file(model_file))

    return model


# For Pylance
if __name__ == '__main__':
    from .sparse_structure_vae import (
        SparseStructureEncoder,
        SparseStructureDecoder,
    )

    from .sparse_structure_flow import SparseStructureFlowModel
    from .ss_flow import (
        PartSSFlowModel,
        ElasticPartSSFlowModel,
    )

    from .structured_latent_vae import (
        SLatEncoder,
        SLatGaussianDecoder,
        SLatRadianceFieldDecoder,
        SLatMeshDecoder,
        ElasticSLatEncoder,
        ElasticSLatGaussianDecoder,
        ElasticSLatRadianceFieldDecoder,
        ElasticSLatMeshDecoder,
    )

    from .structured_latent_flow import (
        SLatFlowModel,
        ElasticSLatFlowModel,
    )
    from .slat_flow import (
        PartSLatFlowModel,
        ElasticPartSLatFlowModel,
    )

    from .articulation_head import (
        ArticulationHead,
    )
