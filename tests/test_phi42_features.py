import torch

from model.DLR.phi42 import Phi42LatentFeatureBuilder
from model.NORS.features_phi42 import Phi42FeatureBuilder


def test_phi42_explicit_half_steps():
    x = torch.arange(32) / 32
    t = torch.arange(3) * 0.0005
    builder = Phi42FeatureBuilder(t, x, x, noise_scale=1)
    mode = ((-1.0) ** torch.arange(32)).expand(1, 32, 32)
    noise = torch.stack((torch.zeros_like(mode), mode, mode), dim=1)
    psi, initial = builder(noise, mode)[..., :2].unbind(-1)

    # The alternating mode has Laplacian eigenvalue -4/dx².
    gain = 1 - 4 * 0.00025 * 32**2
    torch.testing.assert_close(initial[:, 1], mode * gain**2)
    torch.testing.assert_close(psi[:, 1], mode * (1 + gain) / 2)
    torch.testing.assert_close(psi[:, 2], psi[:, 1] * gain**2)

    latent = builder.noise_distribution(noise).requires_grad_()
    rebuilt = Phi42LatentFeatureBuilder(t, x, x)(psi, latent)
    torch.testing.assert_close(rebuilt[..., 1], psi)
    rebuilt[..., 1].square().sum().backward()
    assert latent.grad.abs().sum() > 0
