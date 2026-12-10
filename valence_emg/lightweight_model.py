import torch
import torch.nn as nn

class LightweightCNN(nn.Module):

    def __init__(
        self,
        input_shape=(4, 257, 9),
        num_classes=2,
        drop_prob=0.3
    ):

        super().__init__()

        self.input_shape = tuple(input_shape)

        self.stft_processor = nn.Sequential(

            # Convolutional block 1
            nn.Conv2d(
                self.input_shape[0],
                16,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2),

            # Convolutional block 2
            nn.Conv2d(
                16,
                32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2),

            # Convolutional block 3
            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2),

            # Global average pooling
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten()
        )

        self.classifier = nn.Sequential(
            nn.Dropout(drop_prob),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):

        features = self.stft_processor(x)

        logits = self.classifier(features)

        return logits
