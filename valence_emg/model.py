"""CNN architecture for binary valence classification."""

import torch
import torch.nn as nn


class ValenceCNN(nn.Module):
    """
    CNN for facial EMG-based binary valence
    classification using STFT features.

    Input:
        (batch_size, channels, frequencies, time)

    Output:
        (batch_size, num_classes)
    """

    def __init__(
        self,
        input_shape=(4, 257, 9),
        num_classes=2,
        drop_prob=0.3
    ):
        super().__init__()

        self.input_shape = tuple(input_shape)
        self.num_classes = num_classes
        self.num_channels = input_shape[0]

        self.stft_processor = nn.Sequential(
            nn.Conv2d(
                self.num_channels,
                8,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(8),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2),

            nn.Conv2d(
                8,
                32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2),

            nn.Flatten()
        )

        # Automatically infer flattened feature size
        self.stft_processor.eval()

        with torch.no_grad():

            dummy_input = torch.zeros(
                1, *self.input_shape
            )

            self.flattened_size = (
                self.stft_processor(
                    dummy_input
                ).shape[1]
            )

        self.stft_processor.train()

        self.classifier = nn.Sequential(
            nn.Linear(
                self.flattened_size,
                256
            ),
            nn.LeakyReLU(0.1),
            nn.Dropout(drop_prob),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        features = self.stft_processor(x)

        logits = self.classifier(features)

        return logits
