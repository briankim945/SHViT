'''
Build the SHViT model family
'''
from .shvit import SHViT


def shvit_s1(num_classes: int = 1000, **kwargs) -> SHViT:
    """SHViT-S1: Smallest variant."""
    return SHViT(
        num_classes=num_classes,
        embed_dim=(128, 256, 384),
        partial_dim=(32, 64, 96),
        qk_dim=(16, 16, 16),
        depth=(1, 2, 3),
        types=("i", "s", "s"),
        **kwargs
    )


def shvit_s2(num_classes: int = 1000, **kwargs) -> SHViT:
    """SHViT-S2: Small variant."""
    return SHViT(
        num_classes=num_classes,
        embed_dim=(128, 256, 384),
        partial_dim=(32, 64, 96),
        qk_dim=(16, 16, 16),
        depth=(2, 4, 6),
        types=("i", "s", "s"),
        **kwargs
    )


def shvit_s3(num_classes: int = 1000, **kwargs) -> SHViT:
    """SHViT-S3: Medium variant."""
    return SHViT(
        num_classes=num_classes,
        embed_dim=(128, 256, 512),
        partial_dim=(32, 64, 128),
        qk_dim=(16, 16, 16),
        depth=(2, 4, 6),
        types=("i", "s", "s"),
        **kwargs
    )


def shvit_s4(num_classes: int = 1000, **kwargs) -> SHViT:
    """SHViT-S4: Large variant."""
    return SHViT(
        num_classes=num_classes,
        embed_dim=(160, 320, 640),
        partial_dim=(40, 80, 160),
        qk_dim=(16, 16, 16),
        depth=(2, 4, 12),
        types=("i", "s", "s"),
        **kwargs
    )