from dataclasses import dataclass
from pathlib import Path

@dataclass
class RunConfig:
    output_dir: Path
    image_size: int = 32
    num_classes: int = 10
