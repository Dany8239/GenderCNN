# 1. Import libraries
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader, random_split
from torchvision import datasets
from PIL import Image

transform = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor()])
dataset = datasets.ImageFolder("C:/Users/danyk/Documents/data/training", transform = transform)

trainSize = int(len(dataset)*0.8)
valSize = int(len(dataset) - trainSize)

trainData, valData = random_split(dataset, [trainSize, valSize])

trainLoader = DataLoader(trainData, batch_size=32, shuffle=True)
valLoader = DataLoader(valData, batch_size=32)

class genderCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2), nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(256 * 3 * 3, 64)
        )
drivingEval = genderCNN()
head = nn.Linear(1, 64)

criterion = nn.BCEWithLogitsLoss()