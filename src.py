import numpy as np
import matplotlib.pyplot as plt

import torch
from torch import optim
from torch import nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

import torch.nn.functional as F

BATCH_SIZE = 32
LR = 1e-4

class FeatureDataset(Dataset):
    def __init__(self, split, stats_path="features/norm_stats.npz"):
        self.split = "features/" + split
        self.accents = np.load(f"{self.split}/accents.npy")
        self.features = np.load(f"{self.split}/features.npy", mmap_mode="r")
        self.lengths = np.load(f"{self.split}/lengths.npy")
        self.target_lengths = np.load(f"{self.split}/target_lengths.npy")
        self.targets = np.load(f"{self.split}/targets.npy")
        stats = np.load(stats_path)
        self.mean = stats["mean"]
        self.std = stats["std"]

    def __len__(self):
        return(len(self.accents))

    def __getitem__(self, i):
        # Normalize each mel band using mean/std from preprocess.py
        x = (self.features[i].astype(np.float32) - self.mean) / self.std
        x_features = (torch.from_numpy(x).float().T,
                      torch.tensor(self.lengths[i]),
                      torch.tensor(self.accents[i]),
                      torch.from_numpy(self.targets[i]),
                      torch.tensor(self.target_lengths[i]))
        # Returns (features (80, T), length, accent, targets, target_length)
        return x_features
                

class CNN(nn.Module):
    def __init__(self, n_mels, num_classes=28):
        super().__init__()

        self.conv1 = nn.Conv1d(n_mels, 128, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(128, 128, kernel_size=5, padding=2)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)


    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        # Returns (batch, time/4, 128) features, BiGru + Linear go after this
        return x.permute(0, 2, 1)
        

train_dataset = FeatureDataset("train")
test_dataset = FeatureDataset("test")
valid_dataset = FeatureDataset("valid")

print(len(train_dataset))
print(len(test_dataset))
print(len(valid_dataset))

train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
valid_dataloader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CNN(80, num_classes=28).to(device)

print(model)

criterion = nn.CTCLoss(blank=0, zero_infinity=True)
optimizer = optim.Adam(model.parameters(), lr=LR)

def calculate_loss(model, data, lengths, targets, target_lengths):
    data = data.to(device)
    targets = targets.to(device)

    # Two MaxPool1d(2) layers shrink time by 4; update if the pooling changes.
    input_lengths = lengths // 4
    scores = model(data)
    log_probs = F.log_softmax(scores, dim=2).permute(1,0,2)
    losses = []

    # CTC is computed one clip at a time because of an exploding gradient problem killing training
    for i in range(log_probs.shape[1]):
        losses.append(criterion(log_probs[:, i:i+1],
                                targets[i:i+1],
                                input_lengths[i:i+1],
                                target_lengths[i:i+1],
                                ))
    loss = torch.stack(losses).mean()
    return loss

def evaluate(model, dataloader):
    model.eval()
    total_loss = 0.0
    total_clips = 0

    with torch.no_grad():
        for data, lengths, _, targets, target_lengths in dataloader:
            loss = calculate_loss(model, data, lengths, targets, target_lengths)
            total_loss += loss.item() * data.shape[0]
            total_clips += data.shape[0]

    model.train()
    return total_loss/total_clips


num_epochs=10
for epoch in range(num_epochs):
    model.train()
    print(f"Epoch [{epoch + 1}/{num_epochs}]")

    progress = tqdm(train_dataloader)
    for data, lengths, accents, targets, target_lengths in progress:
        loss = calculate_loss(model, data, lengths, targets, target_lengths)

        optimizer.zero_grad()
        loss.backward()
        # Clip gradients to keep training stable
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        progress.set_postfix(loss=f"{loss.item():.3f}")

    val_loss = evaluate(model, valid_dataloader)
    print(f"val loss: {val_loss:.4f}")