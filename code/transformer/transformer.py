import numpy as np
import torch
import torch.nn as nn

print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))