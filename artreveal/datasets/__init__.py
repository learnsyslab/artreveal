import importlib
import pkgutil

__attributes = {
    'SparseStructureLatent': 'sparse_structure_latent',
    'ImageConditionedSparseStructureLatent': 'sparse_structure_latent',

    'SLat': 'structured_latent',
    'ImageConditionedSLat': 'structured_latent',

    'PartSSDataset': 'ss',
    'PartSLatDataset': 'slat',
}

# Add-on modules register their classes in a `_registry_<module>.py` file next to this one (ATTRIBUTES, same format as
# above), so a build without a module simply has no such file.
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
            raise AttributeError(f"module {__name__} has no attribute {name}")
    return globals()[name]


# For Pylance
if __name__ == '__main__':
    from .sparse_structure_latent import (
        SparseStructureLatent,
        ImageConditionedSparseStructureLatent,
    )
    from .structured_latent import (
        SLat,
        ImageConditionedSLat,
    )
    from .ss import PartSSDataset
    from .slat import PartSLatDataset
