"""rsl_rl symmetry-augmentation configuration options."""

from eden.options.options import ConfigurableOptions


class RslRlSymmetryOptions(ConfigurableOptions):
    """Configuration for symmetry-augmentation in training.

    When ``use_data_augmentation`` is True, a symmetry augmentation function generates
    augmented observations and actions for training. When ``use_mirror_loss`` is True,
    ``mirror_loss_coeff`` weights the symmetry-mirror loss added directly to the agent's
    loss. Algorithms that accept a ``data_augmentation_func`` declare that field on their
    own options (e.g. ``HIMPPOAlgorithmOptions.data_augmentation_func``).

    For more information, see :cite:`mittal2024symmetry`.

    Parameters
    ----------
    use_data_augmentation: bool
        Whether to use symmetry-based data augmentation.
    use_mirror_loss: bool
        Whether to use the symmetry-augmentation loss.
    mirror_loss_coeff: float
        The weight for the symmetry-mirror loss.
    """

    use_data_augmentation: bool = False
    use_mirror_loss: bool = False
    mirror_loss_coeff: float = 0.0
