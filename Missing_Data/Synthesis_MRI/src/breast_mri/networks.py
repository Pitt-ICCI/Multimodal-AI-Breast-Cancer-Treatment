"""Adapted from the MIT-licensed Pix2PixHD-bpe networks.py; see NOTICE.md."""
from functools import partial
import torch
from torch import nn
from .config import ModelConfig

def get_norm_layer(name):
    if name == "BatchNorm2d":
        return partial(nn.BatchNorm2d, affine=True)
    if name == "InstanceNorm2d":
        return partial(nn.InstanceNorm2d, affine=False)
    raise ValueError(f"Unsupported normalization: {name}")

def get_pad_layer(name):
    return {"reflection": nn.ReflectionPad2d, "replication": nn.ReplicationPad2d,
            "zero": nn.ZeroPad2d}[name]


class Generator(nn.Module):

    def __init__(self, opt: ModelConfig):
        super(Generator, self).__init__()
        self.opt = opt
        self.build_model()

    def build_model(self):
        act = nn.ReLU(inplace=True)
        input_ch = self.opt.input_ch
        n_gf = self.opt.n_gf
        norm = get_norm_layer(self.opt.norm_type)
        output_ch = self.opt.output_ch
        pad = get_pad_layer(self.opt.padding_type)
        model = []
        model += [pad(3), nn.Conv2d(input_ch, n_gf, kernel_size=7, padding=0), norm(n_gf), act]
        for _ in range(self.opt.n_downsample):
            model += [nn.Conv2d(n_gf, 2 * n_gf, kernel_size=3, padding=1, stride=2), norm(2 * n_gf), act]
            n_gf *= 2
        for _ in range(self.opt.n_residual):
            model += [ResidualBlock(n_gf, pad, norm, act)]
        for _ in range(self.opt.n_downsample):
            model += [nn.ConvTranspose2d(n_gf, n_gf // 2, kernel_size=3, padding=1, stride=2, output_padding=1), norm(n_gf // 2), act]
            n_gf //= 2
        model += [pad(3), nn.Conv2d(n_gf, output_ch, kernel_size=7, padding=0), nn.Tanh()]
        self.model = nn.Sequential(*model)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError("Generator input must be [batch, 1, height, width]: precontrast only")
        if tuple(x.shape[-2:]) != (self.opt.image_size, self.opt.image_size):
            raise ValueError("Image dimensions must match the checkpoint configuration")
        x = self.model(x)
        return x

class PatchDiscriminator(nn.Module):

    def __init__(self, opt: ModelConfig):
        super(PatchDiscriminator, self).__init__()
        self.opt = opt
        self.build_model()

    def build_model(self):
        act = nn.LeakyReLU(0.2, inplace=True)
        input_channel = self.opt.input_ch + self.opt.output_ch
        n_df = self.opt.n_df
        norm = get_norm_layer(self.opt.norm_type)
        blocks = []
        blocks += [[nn.Conv2d(input_channel, n_df, kernel_size=4, padding=1, stride=2), act]]
        blocks += [[nn.Conv2d(n_df, 2 * n_df, kernel_size=4, padding=1, stride=2), norm(2 * n_df), act]]
        blocks += [[nn.Conv2d(2 * n_df, 4 * n_df, kernel_size=4, padding=1, stride=2), norm(4 * n_df), act]]
        blocks += [[nn.Conv2d(4 * n_df, 8 * n_df, kernel_size=4, padding=1, stride=1), norm(8 * n_df), act]]
        if not self.opt.GAN_type == 'GAN':
            blocks += [[nn.Conv2d(8 * n_df, 1, kernel_size=4, padding=1, stride=1)]]
        else:
            blocks += [[nn.Conv2d(8 * n_df, 1, kernel_size=4, padding=1, stride=1), nn.Sigmoid()]]
        self.n_blocks = len(blocks)
        for i in range(self.n_blocks):
            setattr(self, 'block_{}'.format(i), nn.Sequential(*blocks[i]))

    def forward(self, x):
        result = [x]
        for i in range(self.n_blocks):
            block = getattr(self, 'block_{}'.format(i))
            result.append(block(result[-1]))
        return result[1:]

class Discriminator(nn.Module):

    def __init__(self, opt: ModelConfig):
        super(Discriminator, self).__init__()
        self.opt = opt
        if opt.GAN_type == 'GAN':
            pass
        elif opt.GAN_type == 'LSGAN':
            for i in range(opt.n_D):
                setattr(self, 'Scale_{}'.format(str(i)), PatchDiscriminator(self.opt))
        elif opt.GAN_type == 'WGAN_GP':
            pass

    def forward(self, x):
        result = []
        for i in range(self.opt.n_D):
            result.append(getattr(self, 'Scale_{}'.format(i))(x))
            x = nn.AvgPool2d(kernel_size=3, padding=1, stride=2, count_include_pad=False)(x)
        return result

class ResidualBlock(nn.Module):

    def __init__(self, n_channels, pad, norm, act):
        super(ResidualBlock, self).__init__()
        self.build_block(n_channels, pad, norm, act)

    def build_block(self, n_channels, pad, norm, act):
        block = [pad(1)]
        block += [nn.Conv2d(n_channels, n_channels, kernel_size=3, padding=0, stride=1), norm(n_channels), act]
        block += [pad(1)]
        block += [nn.Conv2d(n_channels, n_channels, kernel_size=3, padding=0, stride=1), norm(n_channels)]
        self.block = nn.Sequential(*block)

    def forward(self, x):
        x = x + self.block(x)
        return x
