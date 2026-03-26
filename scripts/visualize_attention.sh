#!/usr/bin/env bash
set -e
PYTHONPATH=src python -m vit_toolbox.cli   --model vit   --dataset cifar10   --mode visualize-attention   --checkpoint outputs/vit_cifar10/best.pt   --output-dir outputs/vit_attention
