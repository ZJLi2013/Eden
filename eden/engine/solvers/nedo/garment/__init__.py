"""CUDA garment graph for single-environment NeDO rollouts.

Adapted from zhojyu/nedo at 7fdfb8c074c44d8257089f992e37cb431ed58933
under Apache-2.0 (see LICENSE). Quadrants and the CUDA counting grid
share Torch tensors. Triton runs the learned optimizer.
"""
