import torch

try:
    if "file_descriptor" in torch.multiprocessing.get_all_sharing_strategies():
        torch.multiprocessing.set_sharing_strategy("file_descriptor")
except (AssertionError, AttributeError, RuntimeError, ValueError):
    pass

from .logger import test_logging as test_logging
from .models import load_model as load_model
