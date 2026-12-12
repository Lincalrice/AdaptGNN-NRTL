"""Disable xTB inputs in a trained model for feature-ablation evaluation."""
from Model.electronic import XTBFeatureAdapter


def disable_xtb(model):
    """Zero out node, edge, and global xTB availability masks on all xTB adapters."""
    adapters = [module for module in model.modules() if isinstance(module, XTBFeatureAdapter)]
    if not adapters:
        raise ValueError("This model has no xTB adapters")
    for adapter in adapters:
        adapter.force_disable = True
    return model
