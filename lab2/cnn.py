import torch
import torch.nn as nn
conv_layer1 = nn.Conv2d(in_channel=3,out_channels=16,kernels=3,padding=1,stride=1)
conv_layer2 = nn.Conv2d(in_channel = 16,out_channels=32,kernels=3,padding=1,stride=1)
pooling_layer1 = nn.MaxPool2d(kernel_size=2,stride=2)
pooling_layer2 = nn.MaxPool2d(kernel_size=2,stride=2)
dummy_image = torch.randn(1,3,32,32)
conv_output1 = conv_layer1(dummy_image)
conv_output2 = conv_layer1(dummy_image)
pooling_output1 = pooling_layer1(d)
pooling_output2 = pooling_layer2(dummy_image)
