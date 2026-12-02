import torch.nn as nn


def get_module_class_from_name(model: nn.Module, name: str) -> type[nn.Module] | None:
    """finds the class of the first (depth first) module in the model whose class is called name"""

    if model.__class__.__name__ == name:
        return model.__class__

    for child_module in model.children():
        module_class = get_module_class_from_name(child_module, name)
        if module_class is not None:
            return module_class
