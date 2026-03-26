#!/usr/bin/env bash
set -e
PYTHONPATH=src python -m vit_toolbox.cli   --model crossvit   --dataset cifar10   --epochs 10   --batch-size 128   --lr 3e-4   --optimizer adamw   --output-dir outputs/crossvit_cifar10
