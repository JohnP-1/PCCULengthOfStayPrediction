import torch
import torch.nn as nn
from torch.utils.data import Dataset
import torch.optim.lr_scheduler as lr_scheduler
import time
import numpy as np
import matplotlib.pyplot as plt
# from torcheval.metrics.aggregation.auc import AUC
from sklearn.metrics import roc_auc_score
from NeuralNetworkFunctions import EarlyStopper, save_checkpoint, load_checkpoint
import os.path as path



class LSTMModel(nn.Module):

    def __init__(self,
                 input_size,
                 hidden_size,
                 output_size,
                 num_layers,
                 learning_rate=1e-3,
                 batch_first=False,
                 bidirectional=False,
                 dropout_prob=0,
                 device='GPU',
                 seed=42):
        super(LSTMModel, self).__init__()

        self.set_device(device)

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.num_layers = num_layers
        self.learning_rate = learning_rate
        self.batch_first = batch_first
        self.bidirectional = bidirectional
        self.dropout_prob = dropout_prob
        self.seed = seed
        self.n_classes_ = 2
        self.epoch_best = None

        if bidirectional:
            D = 2
        else:
            D = 1

        self.model = nn.ModuleDict({
            'LSTM': nn.LSTM(input_size=input_size,
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            batch_first=batch_first,
                            bidirectional=bidirectional,
                            dropout=dropout_prob),
            'output_layer': nn.Linear(in_features=D * hidden_size,
                                      out_features=output_size)
        })

        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        self.criterion = torch.nn.BCEWithLogitsLoss().to(self.device)

        self.scheduler = lr_scheduler.ReduceLROnPlateau(self.optimizer, patience=10, factor=0.02)

        torch.manual_seed(seed)

    def set_device(self, device):

        if device == 'GPU':
            is_cuda = torch.cuda.is_available()
            # If we have a GPU available, we'll set our device to GPU. We'll use this device variable later in our code.
            if is_cuda:
                self.device = torch.device("cuda")
                # print(torch.device("cuda"))
                # print("GPU is available")
            else:
                self.device = torch.device("cpu")
                print("GPU not available, CPU used")
        else:
            self.device = torch.device("cpu")

    def forward(self, X, hidden):

        self.model['LSTM'].flatten_parameters()
        X, hidden = self.model['LSTM'](X, hidden)
        X = self.model['output_layer'](X)

        return X, hidden

    def initialise_hidden(self, batch_size):

        if self.bidirectional:
            D = 2
        else:
            D = 1

        h_0 = torch.zeros((D*self.num_layers, batch_size, self.hidden_size)).to(self.device)
        c_0 = torch.zeros((D * self.num_layers, batch_size, self.hidden_size)).to(self.device)

        return h_0, c_0

    def fit(self,
            loader_train,
            loader_val,
            n_epochs=1000,
            update_freq=100,
            early_stopping=True,
            patience=25,
            verbose=False,
            plotting=True,
            ):

        self.to(self.device)
        time_start = time.time()
        training_results = []
        validation_results = []
        training_auc = []
        validation_auc = []
        epoch_list = []

        checkpoint_path = path.join('', 'checkpoint.pt')

        epoch = 1
        stop_training = False
        if early_stopping:
            early_stopper = EarlyStopper(patience=patience, min_delta=0.05, smoothing=True)

        while epoch <= n_epochs and not stop_training:

            self.train_epoch(loader_train)
            train_acc = self.test_epoch(loader_train)
            test_acc = self.test_epoch(loader_val)
            train_auc = self.test_epoch_AUC(loader_train)
            test_auc = self.test_epoch_AUC(loader_val)
            if early_stopping:
                stop_training, checkpoint = early_stopper.early_stop(validation_loss=1-test_auc, epoch=epoch)

                if checkpoint:
                    save_checkpoint(epoch,
                                    model=self.model,
                                    optimiser=self.optimizer,
                                    loss=self.criterion,
                                    save_path=checkpoint_path)


            epoch_list.append(epoch)
            training_results.append(train_acc.detach().cpu().numpy())
            validation_results.append(test_acc.detach().cpu().numpy())
            training_auc.append(train_auc)
            validation_auc.append(test_auc)

            if verbose:
                print(f'Completed epoch {epoch}, Training: BCE={train_acc:.3f}, AUC={train_auc:.3f}, Validation: BCE={test_acc:.3f}, AUC={test_auc:.3f}')

            epoch += 1

        if early_stopping:
            self.model, self.optimizer, epoch, self.criterion = load_checkpoint(model=self.model,
                                                                            optimiser=self.optimizer,
                                                                            load_path=checkpoint_path)


        if plotting:
            fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(6, 3), dpi=300)
            ax[0].plot(epoch_list, training_results)
            ax[0].plot(epoch_list, validation_results)
            ax[0].grid()
            ax[0].set_xlabel('Epoch (#)')
            ax[0].set_ylabel('Loss (#)')

            ax[1].plot(epoch_list, training_auc)
            ax[1].plot(epoch_list, validation_auc)
            ax[1].grid()
            ax[1].set_xlabel('Epoch (#)')
            ax[1].set_ylabel('AUC (#)')

            plt.tight_layout()
            plt.show()

        self.epoch_best = epoch

    def train_epoch(self, loader):
        self.model.train()
        for i, data in enumerate(loader):  # Iterate in batches over the training dataset.
            X = data[0].to(self.device)
            y = data[1].to(self.device)

            hidden = self.initialise_hidden(batch_size=X.shape[0])
            out, hidden = self.forward(X, hidden)  # Perform a single forward pass.
            # out = out[:, -1, 0]
            out = torch.squeeze(out, 2)
            # print(out.shape, y[:, :, 0].shape)
            loss = self.criterion(out, y[:, :, 0].float())  # Compute the loss.
            # loss = self.criterion(out[:, 0], y[:, 0, 0].float())  # Compute the loss.
            loss.backward()  # Derive gradients.
            self.optimizer.step()  # Update parameters based on gradients.
            self.optimizer.zero_grad()  # Clear gradients.

    def test_epoch(self, loader):
        self.model.eval()
        with torch.no_grad():
            loss = 0
            # loader = loader.to(self.device)
            for i, data in enumerate(loader):  # Iterate in batches over the training/test dataset.
                # print(f'Testing batch {i+1} of {len(loader)}, memory usage={torch.cuda.memory_usage(device=self.device)}')
                X = data[0].to(self.device)
                y = data[1].to(self.device)
                hidden = self.initialise_hidden(batch_size=X.shape[0])
                out, hidden = self.forward(X, hidden)
                out = torch.squeeze(out, 2)
                # combined = torch.cat((out, y[:, :, 0]), axis=1)
                # print(combined)
                # out = out[:, -1, 0]
                # loss += self.criterion(out[:, 0], y[:, 0].float())
                loss += self.criterion(out, y[:, :, 0].float())

        return loss / len(loader)  # Return the loss

    def test_epoch_AUC(self, loader):
        self.model.eval()
        with torch.no_grad():
            loss = 0
            # loader = loader.to(self.device)
            y_actual = []
            y_preds = []
            for i, data in enumerate(loader):  # Iterate in batches over the training/test dataset.
                # print(f'Testing batch {i+1} of {len(loader)}, memory usage={torch.cuda.memory_usage(device=self.device)}')
                X = data[0].to(self.device)
                y = data[1].to(self.device)
                hidden = self.initialise_hidden(batch_size=X.shape[0])
                out, hidden = self.forward(X, hidden)
                out = torch.sigmoid(out)
                out = torch.squeeze(out, 2)
                # out = out[:, 0]

                y_actual.append(y[:, :, 0])
                y_preds.append(out)

            y_actual = torch.cat(y_actual)
            y_preds = torch.cat(y_preds)

            auc_score = roc_auc_score(y_actual.detach().cpu().numpy(), y_preds.detach().cpu().numpy(), average='weighted')

        return auc_score  # Return the AUC

    def predict(self, loader):
        self.model.eval()
        with torch.no_grad():
            preds = []
            actual = []
            # loader = loader.to(self.device)
            for i, data in enumerate(loader):  # Iterate in batches over the training/test dataset.
                # print(f'Testing batch {i+1} of {len(loader)}, memory usage={torch.cuda.memory_usage(device=self.device)}')
                X = data[0].to(self.device)
                y = data[1].numpy()

                hidden = self.initialise_hidden(batch_size=X.shape[0])

                out, hidden = self.forward(X, hidden)
                out = torch.round(torch.sigmoid(out))
                out = torch.squeeze(out, 2)
                out = out[:, 0]
                # out = torch.squeeze(out)
                # out = out[:, -1, 0]

                preds.append(out.detach().cpu().numpy().astype(np.int32))
                actual.append(y[:, 0])

            preds = np.hstack(preds)
            actual = np.vstack(actual)

        return preds.reshape((-1, 1)), actual.reshape((-1, 1))

    def predict_proba(self, loader):

        self.model.eval()
        with torch.no_grad():
            preds = []
            actual = []
            # loader = loader.to(self.device)
            for i, data in enumerate(loader):  # Iterate in batches over the training/test dataset.
                # print(f'Testing batch {i+1} of {len(loader)}, memory usage={torch.cuda.memory_usage(device=self.device)}')
                X = data[0].to(self.device)
                y = data[1].numpy()

                # print(X.shape, y.shape)
                preds_batch = np.zeros((X.shape[0], self.n_classes_))

                hidden = self.initialise_hidden(batch_size=X.shape[0])

                out, hidden = self.forward(X, hidden)
                out = torch.sigmoid(out)
                out = torch.squeeze(out, 2)
                # print(out.shape)
                # out = out[:, -1, 0]

                preds_batch[:, 1] = out[:, -1].detach().cpu().numpy()
                preds_batch[:, 0] = 1 - preds_batch[:, 1]

                preds.append(preds_batch)
                actual.append(y[:, 0])

                # print(preds_batch.shape, y[:, 0].shape)

            preds = np.vstack(preds)
            actual = np.vstack(actual)

        return preds, actual.reshape((-1, 1))


