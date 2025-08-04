from torch.utils.data import Dataset, DataLoader
import numpy as np


class CustomDataSet(Dataset):

    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return self.X.shape[1]

    def __getitem__(self, idx):

        X = self.X[:, idx, :]
        y = self.y[:, idx, :]
        return X, y
