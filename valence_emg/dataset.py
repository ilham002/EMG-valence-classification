"""Participant-independent STFT dataset utilities."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader


class EMGSTFTDataset(Dataset):
    """
    Participant-level STFT dataset for
    binary valence classification.

    Each sample contains:
        features: float32 tensor (4, 257, 9)
        label: int64 tensor
    """

    def __init__(
        self,
        data_dir,
        metadata,
        normalization,
        input_shape=(4, 257, 9)
    ):

        self.data_dir = Path(data_dir)

        self.metadata = (
            metadata.copy()
            .reset_index(drop=True)
        )

        self.normalization = normalization
        self.input_shape = tuple(input_shape)

        assert normalization in [
            "max_abs",
            "resting_rms",
            "neutral_rms"
        ]

        assert len(self.metadata) > 0
        assert self.metadata["window_id"].is_unique
        assert self.metadata["label"].isin([0, 1]).all()

        self.feature_arrays = {}
        self.sample_index = [None] * len(self.metadata)

        grouped_metadata = self.metadata.groupby(
            ["split", "participant_id"],
            sort=False
        )

        for (split, participant_id), group in grouped_metadata:

            participant_id = int(participant_id)

            participant_dir = (
                self.data_dir
                / split.lower()
                / f"P{participant_id:02d}"
            )

            participant_metadata = pd.read_csv(
                participant_dir / "window_metadata.csv"
            )

            features = np.load(
                participant_dir / f"{normalization}.npy",
                mmap_mode="r",
                allow_pickle=False
            )

            labels = np.load(
                participant_dir / "labels.npy",
                allow_pickle=False
            )

            assert features.shape == (
                len(participant_metadata),
                *self.input_shape
            )

            assert features.dtype == np.float32
            assert participant_metadata["window_id"].is_unique

            np.testing.assert_array_equal(
                labels,
                participant_metadata["label"].to_numpy()
            )

            participant_key = (
                split,
                participant_id
            )

            self.feature_arrays[participant_key] = features

            local_index_lookup = {
                window_id: local_idx
                for local_idx, window_id in enumerate(
                    participant_metadata["window_id"]
                )
            }

            for global_idx, row in group.iterrows():

                local_idx = local_index_lookup[
                    row["window_id"]
                ]

                assert labels[local_idx] == row["label"]

                self.sample_index[global_idx] = (
                    participant_key,
                    local_idx
                )

        assert all(
            item is not None
            for item in self.sample_index
        )

        self.labels = self.metadata[
            "label"
        ].to_numpy(dtype=np.int64)

    def __len__(self):

        return len(self.metadata)

    def __getitem__(self, idx):

        participant_key, local_idx = (
            self.sample_index[idx]
        )

        features = np.array(
            self.feature_arrays[
                participant_key
            ][local_idx],
            dtype=np.float32,
            copy=True
        )

        features = torch.from_numpy(features)

        label = torch.tensor(
            self.labels[idx],
            dtype=torch.long
        )

        return features, label

def get_fold_metadata(metadata, fold):

    assert fold in [1, 2, 3, 4, 5]

    development = metadata.loc[
        metadata["split"] == "Development"
    ].copy()

    assert development["validation_fold"].isin(
        [1, 2, 3, 4, 5]
    ).all()

    train_metadata = (
        development.loc[
            development["validation_fold"] != fold
        ]
        .reset_index(drop=True)
    )

    val_metadata = (
        development.loc[
            development["validation_fold"] == fold
        ]
        .reset_index(drop=True)
    )

    train_participants = set(
        train_metadata["participant_id"]
    )

    val_participants = set(
        val_metadata["participant_id"]
    )

    assert len(train_participants) == 24
    assert len(val_participants) == 6

    assert train_participants.isdisjoint(
        val_participants
    )

    assert len(train_metadata) + len(val_metadata) == len(
        development
    )

    assert set(train_metadata["window_id"]).isdisjoint(
        val_metadata["window_id"]
    )

    assert set(train_metadata["label"]) == {0, 1}
    assert set(val_metadata["label"]) == {0, 1}

    return train_metadata, val_metadata

def create_fold_dataloaders(
    data_dir,
    metadata,
    fold,
    normalization,
    input_shape=(4, 257, 9),
    batch_size=32,
    num_workers=0,
    seed=42,
    pin_memory=False
):

    train_metadata, val_metadata = get_fold_metadata(
        metadata,
        fold
    )

    train_dataset = EMGSTFTDataset(
        data_dir=data_dir,
        metadata=train_metadata,
        normalization=normalization,
        input_shape=input_shape
    )

    val_dataset = EMGSTFTDataset(
        data_dir=data_dir,
        metadata=val_metadata,
        normalization=normalization,
        input_shape=input_shape
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )

    return train_loader, val_loader

