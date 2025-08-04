import torch
from torch.utils.data import Dataset
import statsmodels.api as sm
import matplotlib.pyplot as plt
import numpy as np
import warnings

class EarlyStopper:
    def __init__(self, patience=1, min_delta=0, smoothing=True):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = 1e50
        self.min_epoch = 0
        # self.min_validation_loss = np.inf
        self.validation_loss = []
        self.epoch = []
        self.smoothing = smoothing

    def early_stop(self, validation_loss, epoch):

        self.validation_loss.append(validation_loss)
        self.epoch.append(epoch)

        validation_loss = self.validation_loss

        if self.smoothing:

            n = 5
            if epoch < n:
                minimum_validation = np.mean(validation_loss)
            else:
                minimum_validation = np.mean(validation_loss[-n:])

        # minimum_validation = min(validation_loss)
        # minimum_epoch = self.epoch[validation_loss.index(minimum_validation)]

        if minimum_validation < self.min_validation_loss:
            self.min_validation_loss = minimum_validation
            self.minimum_epoch = epoch

        if self.minimum_epoch == epoch:
            checkpoint = True
        else:
            checkpoint = False

        # print(minimum_epoch, epoch, checkpoint)

        if self.minimum_epoch <= (epoch - self.patience):
            # print(f'Stopping Epoch = {epoch - self.patience}')
            # plt.plot(self.epoch, validation_loss)
            # plt.plot(self.epoch, self.validation_loss, '.')
            # plt.plot(self.minimum_epoch, self.min_validation_loss, 'or')
            # plt.show()
            return True, checkpoint
        else:
            return False, checkpoint


def save_checkpoint(epoch, model, optimiser, loss, save_path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimiser.state_dict(),
        'loss': loss,
    }, save_path)

def load_checkpoint(model, optimiser, load_path):

    checkpoint = torch.load(load_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimiser.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']

    return model, optimiser, epoch, loss