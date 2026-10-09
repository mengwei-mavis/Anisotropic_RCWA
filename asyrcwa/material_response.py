"""Short calls to native material tensors and component ratios."""
from . import _backend

__all__ = ["tensors", "tensors_batch", "eps_ratio", "wsm_gamma", "inas_gamma", "big_eps"]

tensors = _backend.MaterialModelTensors
tensors_batch = _backend.MaterialModelTensorsBatch
eps_ratio = _backend.MaterialTensorComponentRatio
big_eps = _backend.bismuth_iron_garnet_epsilon_tensor


def wsm_gamma(wavelengths_um, parameters=None):
    """Return |epsilon_xz| / |epsilon_xx| for the WSM model."""
    return eps_ratio("WSM", wavelengths_um, parameters)


def inas_gamma(wavelengths_um, parameters=None):
    """Return |epsilon_xz| / |epsilon_xx| for magnetized InAs."""
    return eps_ratio("InAsMagneto", wavelengths_um, parameters)
