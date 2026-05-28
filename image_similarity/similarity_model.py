__all__ = ['ConvEncoder', 'ConvDecoder']
import torch
import torch.nn as nn

class ConvEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        # 五个卷积层
        self.conv1 = nn.Conv2d(3, 16, 3, 1,1)
        self.conv2 = nn.Conv2d(16, 32, 3, 1,1)
        self.conv3 = nn.Conv2d(32, 64, 3, 1,1)
        self.conv4 = nn.Conv2d(64, 128, 3, 1,1)
        self.conv5 = nn.Conv2d(128, 256, 3, 1,1)
        # 通用池化层
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = self.pool(x)
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = torch.relu(self.conv3(x))
        x = self.pool(x)
        x = torch.relu(self.conv4(x))
        x = self.pool(x)
        x = torch.relu(self.conv5(x))
        x = self.pool(x)
        return x

class ConvDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        # 5层转置卷积
        self.conv_t1 = nn.ConvTranspose2d(256, 128, 2,2)
        self.conv_t2 = nn.ConvTranspose2d(128, 64, 2,2)
        self.conv_t3 = nn.ConvTranspose2d(64, 32, 2,2)
        self.conv_t4 = nn.ConvTranspose2d(32, 16, 2,2)
        self.conv_t5 = nn.ConvTranspose2d(16, 3, 2,2)

    def forward(self, x):
        x = torch.relu(self.conv_t1(x))
        x = torch.relu(self.conv_t2(x))
        x = torch.relu(self.conv_t3(x))
        x = torch.relu(self.conv_t4(x))
        # 最后一层激活函数用sigmoid，将输出限制在（0，1）范围内
        x = torch.sigmoid(self.conv_t5(x))
        return x

if __name__ == '__main__':
    input = torch.randn(10,3,64,64)
    encoder = ConvEncoder()
    decoder = ConvDecoder()

    encoded_feature = encoder(input)
    output = decoder(encoded_feature)
    print("编码器输出特征性状：",encoded_feature.size())
    print("解码器输出特征性状：",output.size())