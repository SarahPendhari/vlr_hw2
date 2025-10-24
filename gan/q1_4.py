import os

import torch
import torch.nn.functional as F
from utils import get_args

from networks import Discriminator, Generator
from train import train_model


def compute_discriminator_loss(
    discrim_real, discrim_fake, discrim_interp, interp, lamb
):
    ##################################################################
    # TODO: 1.4: Implement LSGAN loss for discriminator.
    # Do not use discrim_interp, interp, lamb. They are placeholders
    # for Q1.5.
    ##################################################################
    # LSGAN discriminator loss with a=0, b=1, c=1 (from equation 2)
    # L_D = 0.5 * E[(D(x) - b)^2] + 0.5 * E[(D(G(z)) - a)^2]
    # With b=1 (real label) and a=0 (fake label):
    # L_D = 0.5 * E[(D(x) - 1)^2] + 0.5 * E[D(G(z))^2]
    
    loss_real = torch.mean((discrim_real - 1) ** 2)
    loss_fake = torch.mean(discrim_fake ** 2)
    loss = 0.5 * (loss_real + loss_fake)
    ##################################################################
    #                          END OF YOUR CODE                      #
    ##################################################################
    return loss


def compute_generator_loss(discrim_fake):
    ##################################################################
    # TODO: 1.4: Implement LSGAN loss for generator.
    ##################################################################
    # LSGAN generator loss with c=1 (from equation 2)
    # L_G = 0.5 * E[(D(G(z)) - c)^2]
    # With c=1 (label generator wants discriminator to believe):
    # L_G = 0.5 * E[(D(G(z)) - 1)^2]
    
    loss = 0.5 * torch.mean((discrim_fake - 1) ** 2)
    ##################################################################
    #                          END OF YOUR CODE                      #
    ##################################################################
    return loss


if __name__ == "__main__":
    args = get_args()
    gen = Generator().cuda()
    disc = Discriminator().cuda()
    prefix = "data_ls_gan/"
    os.makedirs(prefix, exist_ok=True)

    train_model(
        gen,
        disc,
        num_iterations=int(3e4),
        batch_size=256,
        prefix=prefix,
        gen_loss_fn=compute_generator_loss,
        disc_loss_fn=compute_discriminator_loss,
        log_period=1000,
        amp_enabled=not args.disable_amp,
    )