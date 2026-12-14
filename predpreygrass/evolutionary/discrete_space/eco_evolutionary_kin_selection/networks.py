"""The trained policy networks in plain torch: one network for all animals of a species, or one per animal."""
import numpy as np
import torch
import torch.nn.functional as F

from .trained_policies import module_dir

LAYERS = ("encoder.actor_encoder.net.0.cnn.1", "encoder.actor_encoder.net.0.cnn.4", "encoder.actor_encoder.net.0.cnn.7", "pi.net.mlp.0")


def load_weights(runs_dir, training_seed, species, device="cpu"):
    from ray.rllib.core.rl_module.rl_module import RLModule

    state = RLModule.from_checkpoint(str(module_dir(runs_dir, training_seed) / f"{species}_policy")).state_dict()
    return [state[f"{k}.{part}"].detach().to(device).float() for k in LAYERS for part in ("weight", "bias")]


@torch.no_grad()
def logits(w, obs):
    """One network for all. The first axis of an observation (border, predators, prey, grass) is the image height, as RLlib has it."""
    x = obs.permute(0, 3, 1, 2)
    for i in (0, 2, 4):
        x = F.relu(F.conv2d(x, w[i], w[i + 1], padding=1))
    return F.linear(x.permute(0, 2, 3, 1).flatten(1), w[6], w[7])


@torch.no_grad()
def logits_each(w, obs):
    """Animal k uses its own network w[...][k]."""
    n, x = len(obs), obs.permute(0, 3, 1, 2)
    for i in (0, 2, 4):
        patches = F.unfold(x, 3, padding=1)
        x = F.relu(torch.baddbmm(w[i + 1][:, :, None], w[i].flatten(2), patches)).view(n, -1, *x.shape[2:])
    return torch.baddbmm(w[7][:, :, None], w[6], x.permute(0, 2, 3, 1).reshape(n, -1, 1))[:, :, 0]


def sample(x, generator):
    """Actions drawn from the policies' own probabilities."""
    u = torch.rand(x.shape, generator=generator, device=x.device, dtype=torch.float64).clamp_min(1e-300)
    return torch.argmax(x.double() - torch.log(-torch.log(u)), 1).cpu().numpy().astype(np.int64)
