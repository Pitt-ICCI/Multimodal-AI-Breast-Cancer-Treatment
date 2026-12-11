"""Explicit, serializable model and optimization settings."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class ModelConfig:
    image_size: int = 512
    n_gf: int = 64
    n_df: int = 64
    n_downsample: int = 4
    n_residual: int = 9
    norm_type: str = "InstanceNorm2d"
    padding_type: str = "reflection"
    n_D: int = 2

    def __post_init__(self):
        for name in ("image_size", "n_gf", "n_df", "n_downsample", "n_residual", "n_D"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.n_downsample > 6 or self.n_D > 3:
            raise ValueError("At most six downsampling stages and three discriminators are supported")
        if self.image_size < max(64, 2 ** (self.n_downsample + 1), 32 * 2 ** (self.n_D - 1)):
            raise ValueError("image_size is too small for the generator/discriminator configuration")
        if self.image_size % (2 ** self.n_downsample):
            raise ValueError("image_size must be divisible by 2**n_downsample")
        if self.norm_type not in {"InstanceNorm2d", "BatchNorm2d"}:
            raise ValueError("Unsupported normalization")
        if self.padding_type not in {"reflection", "replication", "zero"}:
            raise ValueError("Unsupported padding")

    @property
    def input_ch(self):
        return 1

    @property
    def output_ch(self):
        return 1

    @property
    def GAN_type(self):
        return "LSGAN"

@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 100
    batch_size: int = 1
    learning_rate: float = 0.0002
    beta1: float = 0.5
    beta2: float = 0.999
    lambda_feature: float = 10.0
    lambda_l1: float = 0.0
    lambda_tumor: float = 0.0
    lambda_bpe: float = 0.0
    lambda_breast: float = 0.0
    decay_start: int = 100
    seed: int = 42
    workers: int = 0

    def __post_init__(self):
        for name in ("epochs", "batch_size", "decay_start"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.workers) is not int or self.workers < 0:
            raise ValueError("workers must be a nonnegative integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for name in ("learning_rate", "lambda_feature", "lambda_l1", "lambda_tumor", "lambda_bpe", "lambda_breast"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0 or (name == "learning_rate" and value == 0):
                raise ValueError(f"Invalid {name}")
        if not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1:
            raise ValueError("Adam betas must be in [0, 1)")
