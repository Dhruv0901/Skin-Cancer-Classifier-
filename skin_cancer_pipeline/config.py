from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class PipelineConfig:
    data_dir: Path = Path("ISIC-images")
    metadata_filename: str = "metadata.csv"
    artifacts_dir: Path = Path("artifacts")
    checkpoint_name: str = "best_model.pt"
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 0
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 5
    validation_size: float = 0.2
    random_state: int = 42
    mean: tuple[float, float, float] = (
        0.7637338042259216,
        0.5460326671600342,
        0.5707383751869202,
    )
    std: tuple[float, float, float] = (
        0.14131124317646027,
        0.1526990830898285,
        0.16986294090747833,
    )
    label_map: dict[str, int] = field(
        default_factory=lambda: {"Benign": 0, "Malignant": 1}
    )

    @property
    def metadata_path(self) -> Path:
        return self.data_dir / self.metadata_filename

    @property
    def checkpoint_path(self) -> Path:
        return self.artifacts_dir / self.checkpoint_name
