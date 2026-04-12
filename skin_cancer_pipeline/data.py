from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import PipelineConfig


@dataclass(slots=True)
class DatasetBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    train_df: pd.DataFrame
    val_df: pd.DataFrame


class SkinCancerDataset(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        data_dir: Path,
        label_map: dict[str, int],
        transform: transforms.Compose,
    ) -> None:
        self.dataframe = dataframe.reset_index(drop=True)
        self.data_dir = data_dir
        self.label_map = label_map
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.dataframe.iloc[index]
        image_path = self.data_dir / f"{row['isic_id']}.jpg"
        image = Image.open(image_path).convert("RGB")
        label = self.label_map[row["diagnosis_1"]]
        return self.transform(image), torch.tensor(label, dtype=torch.long)


def build_transforms(config: PipelineConfig) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((config.image_size, config.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.mean, std=config.std),
        ]
    )


def load_metadata(config: PipelineConfig) -> pd.DataFrame:
    df = pd.read_csv(config.metadata_path)
    df = df[df["diagnosis_1"].isin(config.label_map)].copy()
    missing = [
        image_id
        for image_id in df["isic_id"].tolist()
        if not (config.data_dir / f"{image_id}.jpg").exists()
    ]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} images. First missing id: {missing[0]}")
    return df


def create_splits(
    df: pd.DataFrame, config: PipelineConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    return train_test_split(
        df,
        test_size=config.validation_size,
        random_state=config.random_state,
        stratify=df["diagnosis_1"],
    )


def create_dataloaders(config: PipelineConfig) -> DatasetBundle:
    df = load_metadata(config)
    train_df, val_df = create_splits(df, config)
    transform = build_transforms(config)

    train_dataset = SkinCancerDataset(
        dataframe=train_df,
        data_dir=config.data_dir,
        label_map=config.label_map,
        transform=transform,
    )
    val_dataset = SkinCancerDataset(
        dataframe=val_df,
        data_dir=config.data_dir,
        label_map=config.label_map,
        transform=transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    return DatasetBundle(train_loader, val_loader, train_df, val_df)
