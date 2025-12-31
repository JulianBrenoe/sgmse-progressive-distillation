# Progressive Distillation for SGMSE

This repository contains a minimal reference implementation of progressive
distillation adapted to the SGMSE framework, as described in:

> Progressive Distillation of Score-Based Generative Models for Speech Enhancement

The code is intended for research and reproducibility purposes.

## Files
- `distiller.py`: Progressive distillation training loop
- `ddim_sampler.py`: Deterministic DDIM sampler adapted to SGMSE

## Requirements
- PyTorch
- SGMSE (official implementation)

This code depends on the original SGMSE repository:
https://github.com/sp-uhh/sgmse
