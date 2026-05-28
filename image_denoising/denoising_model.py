__all__ = ['ConvDenoiser']

import torch
import torch.nn as nn

class ConvDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride= 1,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 16, kernel_size=3, stride= 1,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 8, kernel_size=3, stride= 1,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(8, 8, kernel_size=3, stride= 2),
            nn.ReLU(),
            nn.ConvTranspose2d(8, 16, kernel_size=2, stride= 2),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 32, kernel_size=2, stride= 2),
            nn.ReLU(),
            nn.Conv2d(32,3, kernel_size=3, stride= 1,padding=1),
            nn.Sigmoid(),
        )
    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x


if __name__ == '__main__':
    # 定义输入数据
    input = torch.randn(1, 3, 68,68)
    denoiser = ConvDenoiser()
    output = denoiser(input)
    print(output.size())
