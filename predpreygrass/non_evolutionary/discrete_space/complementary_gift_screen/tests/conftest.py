"""One torch thread for the tests: with many threads the small policy calls slow each other down on a busy machine."""
import torch

torch.set_num_threads(1)
