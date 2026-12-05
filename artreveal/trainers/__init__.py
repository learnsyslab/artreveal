import importlib
import pkgutil

__attributes = {
    'BasicTrainer': 'basic',

    'FlowMatchingTrainer': 'flow_matching.flow_matching',
    'FlowMatchingCFGTrainer': 'flow_matching.flow_matching',
    'ImageConditionedFlowMatchingCFGTrainer': 'flow_matching.flow_matching',
    'PartSSTrainer': 'flow_matching.ss',

    'SparseFlowMatchingTrainer': 'flow_matching.sparse_flow_matching',
    'SparseFlowMatchingCFGTrainer': 'flow_matching.sparse_flow_matching',
    'ImageConditionedSparseFlowMatchingCFGTrainer': 'flow_matching.sparse_flow_matching',
    'PartSLatTrainer': 'flow_matching.slat',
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
    from .basic import BasicTrainer

    from .flow_matching.flow_matching import (
        FlowMatchingTrainer,
        FlowMatchingCFGTrainer,
        ImageConditionedFlowMatchingCFGTrainer,
    )
    from .flow_matching.ss import (
        PartSSTrainer,
    )

    from .flow_matching.sparse_flow_matching import (
        SparseFlowMatchingTrainer,
        SparseFlowMatchingCFGTrainer,
        ImageConditionedSparseFlowMatchingCFGTrainer,
    )
    from .flow_matching.slat import (
        PartSLatTrainer,
    )
