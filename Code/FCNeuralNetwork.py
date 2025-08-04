import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import numpy as np
import random
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_curve, auc, roc_auc_score, average_precision_score


from CustomDataSet import CustomDataSet
from helper_functions import *

import time

class FCNeuralNetwork(nn.Module):
    def __init__(self,
                 input_dim,
                 output_dim,
                 hidden_dim,
                 n_layers,
                 batch_size,
                 learning_rate=0.01,
                 p_dropout=0.1,
                 batch_norm=True,
                 activation_type='LReLU',
                 seed=42,
                 device='GPU'):
        super(FCNeuralNetwork, self).__init__()

        self.set_device(device)
        torch.manual_seed(seed)

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.n_layers = n_layers
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.p_dropout = p_dropout
        self.batch_norm = batch_norm

        self.layers = nn.ModuleList([nn.Linear(input_dim, hidden_dim)])
        self.layers.append(nn.Dropout(p_dropout))
        if activation_type == 'PReLU':
            self.layers.append(nn.PReLU())
        elif activation_type == 'LReLU':
            self.layers.append(nn.LeakyReLU())

        if n_layers > 1:
            for i in range(n_layers-1):
                self.layers.append(nn.Linear(hidden_dim, hidden_dim))
                if activation_type == 'PReLU':
                    self.layers.append(nn.PReLU())
                elif activation_type == 'LReLU':
                    self.layers.append(nn.LeakyReLU())

                self.layers.append(nn.Dropout(p_dropout))
                if self.batch_norm:
                    self.layers.append(nn.BatchNorm1d(hidden_dim))

        self.layers.append(nn.Linear(hidden_dim, output_dim))

        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        self.criterion = torch.nn.BCEWithLogitsLoss().to(self.device)

        self.classes_ = [1, 0]
        self.n_classes_ = 2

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

    def reset_parameters(self):
        for layer in self.layers:
           if hasattr(layer, 'reset_parameters'):
               layer.reset_parameters()

    def forward(self, x):

        # x = x.to(self.device)

        for i in range(len(self.layers)):
            x = self.layers[i](x)

        # Apply softmax to x

        return x

    def train_model(self, loader_train,
                    loader_val,
                    n_epochs=1000,
                    update_freq=100,
                    verbose=False,
                    plotting=True,
                    save=True):

        self.to(self.device)
        time_start = time.time()
        training_results = []
        validation_results = []
        epoch_list = []
        for epoch in range(0, n_epochs):
            self.train_epoch(loader_train)
            if epoch % update_freq == 0 and epoch != 0:
                train_acc = self.test_epoch(loader_train)
                test_acc = self.test_epoch(loader_val)
                epoch_list.append(epoch + 1)
                training_results.append(train_acc.detach().cpu().numpy())
                validation_results.append(test_acc.detach().cpu().numpy())
                if verbose:
                    print(f'Epoch: {epoch+1}, Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f} in {time.time()-time_start:.1f}s')
                time_start = time.time()

        if plotting:
            plt.plot(epoch_list, training_results)
            plt.plot(epoch_list, validation_results)
            plt.grid()
            plt.xlabel('Epoch (#)')
            plt.ylabel('Loss (#)')
            plt.show()

    def train_epoch(self, loader):
        self.train()
        # loader = loader.to(self.device)
        for i, data in enumerate(loader):  # Iterate in batches over the training dataset.
            # print(data)
            X = data[0].to(self.device)
            y = data[1].to(self.device)

            out = self.forward(X)  # Perform a single forward pass.
            out = torch.flatten(out).to(self.device)
            loss = self.criterion(out, y.float())  # Compute the loss.
            loss.backward()  # Derive gradients.
            self.optimizer.step()  # Update parameters based on gradients.
            self.optimizer.zero_grad()  # Clear gradients.
    #
    def test_epoch(self, loader):
        self.eval()
        with torch.no_grad():
            loss = 0
            for i, data in enumerate(loader):  # Iterate in batches over the training/test dataset.
                X = data[0].to(self.device)
                y = data[1].to(self.device)
                out = self.forward(X)
                out = torch.flatten(out).to(self.device)
                loss += self.criterion(out, y.float())

        return loss / len(loader)  # Return the loss

    def predict(self, X):
        self.eval()

        X = torch.tensor(X, dtype=torch.float).to(self.device)

        out = self.forward(X)
        out = torch.sigmoid(out)

        preds = torch.flatten(out).detach().cpu().numpy().astype(np.int32)

        return preds

    def predict_proba(self, X):

        self.eval()

        preds = np.zeros((X.shape[0], self.n_classes_))

        X = torch.tensor(X, dtype=torch.float).to(self.device)

        out = self.forward(X)
        out = torch.sigmoid(out)

        preds[:, 0] = torch.flatten(out).detach().cpu().numpy()
        preds[:, 1] = 1 - preds[:, 0]

        return preds

    def cv_experiment(self, x_data,
                      y_data,
                      x_test,
                      y_test,
                      target_column,
                      train_split,
                      n_cv,
                      batch_size,
                      n_epochs,
                      seed):

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        cv_seeds, _ = generate_seeds(n=n_cv,
                                     seed=seed)

        experiment_results = create_experiment_results_dict()

        for cv_seed in cv_seeds:

            cv_seed = int(cv_seed)
            idx = list(x_data.index)

            idx_train, idx_validation = split(idx, split=train_split, shuffle=True, seed=cv_seed)

            X_train = x_data.loc[idx_train, :]
            X_validation = x_data.loc[idx_validation, :]

            y_train = y_data.loc[idx_train]
            y_validation = y_data.loc[idx_validation]
            y_test = y_test.loc[:]

            n_train = X_train.shape[0]

            # Scale the X data
            scaler = StandardScaler().fit(X_train)

            X_train = scaler.transform(X_train)
            X_validation = scaler.transform(X_validation)
            X_test = scaler.transform(x_test)

            Dataset_train = CustomDataSet(X=torch.tensor(X_train, dtype=torch.float), y=torch.tensor(y_train.values, dtype=torch.long))
            Dataset_validation = CustomDataSet(X=torch.tensor(X_validation, dtype=torch.float), y=torch.tensor(y_validation.values, dtype=torch.long))

            loader_training = DataLoader(Dataset_train, batch_size=batch_size, shuffle=True, num_workers=6)
            loader_validation = DataLoader(Dataset_validation, batch_size=batch_size, shuffle=True, num_workers=6)

            self.reset_parameters()

            self.train_model(loader_training,
                            loader_validation,
                            n_epochs=n_epochs,
                            update_freq=10000,
                            verbose=False,
                            plotting=False,
                            save=False)

            y_pred_train = self.predict(X_train)
            y_pred_val = self.predict(X_validation)
            y_pred_test = self.predict(X_test)

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(roc_auc_score(y_train,
                                                                                      y_pred_train,
                                                                                      average='weighted'),
                                                                        roc_auc_score(y_validation,
                                                                                      y_pred_val,
                                                                                      average='weighted'),
                                                                        roc_auc_score(y_test,
                                                                                      y_pred_test,
                                                                                      average='weighted')),
                                                                metric='roc_auc')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(f1_score(y_train,
                                                                                 y_pred_train,
                                                                                 pos_label=1,
                                                                                 average='weighted'),
                                                                        f1_score(y_validation,
                                                                                 y_pred_val,
                                                                                 pos_label=1,
                                                                                 average='weighted'),
                                                                        f1_score(y_test,
                                                                                 y_pred_test,
                                                                                 pos_label=1,
                                                                                 average='weighted')),
                                                                metric='f1')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(average_precision_score(y_train,
                                                                                                y_pred_train,
                                                                                                pos_label=1,
                                                                                                average='weighted'),
                                                                        average_precision_score(y_validation,
                                                                                                y_pred_val,
                                                                                                pos_label=1,
                                                                                                average='weighted'),
                                                                        average_precision_score(y_test,
                                                                                                y_pred_test,
                                                                                                pos_label=1,
                                                                                                average='weighted')),
                                                                metric='average_precision')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_precision(y_train, y_pred_train),
                                                                        calculate_precision(y_validation, y_pred_val),
                                                                        calculate_precision(y_test, y_pred_test)),
                                                                metric='precision')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_recall(y_train, y_pred_train),
                                                                        calculate_recall(y_validation, y_pred_val),
                                                                        calculate_recall(y_test, y_pred_test)),
                                                                metric='recall')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_specificity(y_train, y_pred_train),
                                                                        calculate_specificity(y_validation, y_pred_val),
                                                                        calculate_specificity(y_test, y_pred_test)),
                                                                metric='specificity')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_FNR(y_train, y_pred_train),
                                                                        calculate_FNR(y_validation, y_pred_val),
                                                                        calculate_FNR(y_test, y_pred_test)),
                                                                metric='fnr')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_FPR(y_train, y_pred_train),
                                                                        calculate_FPR(y_validation, y_pred_val),
                                                                        calculate_FPR(y_test, y_pred_test)),
                                                                metric='fpr')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_LR_positive(y_train, y_pred_train),
                                                                        calculate_LR_positive(y_validation, y_pred_val),
                                                                        calculate_LR_positive(y_test, y_pred_test)),
                                                                metric='lr_positive')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_LR_negative(y_train, y_pred_train),
                                                                        calculate_LR_negative(y_validation, y_pred_val),
                                                                        calculate_LR_negative(y_test, y_pred_test)),
                                                                metric='lr_negative')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_accuracy(y_train, y_pred_train),
                                                                        calculate_accuracy(y_validation, y_pred_val),
                                                                        calculate_accuracy(y_test, y_pred_test)),
                                                                metric='accuracy')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_balancedaccuracy(y_train, y_pred_train),
                                                                        calculate_balancedaccuracy(y_validation, y_pred_val),
                                                                        calculate_balancedaccuracy(y_test, y_pred_test)),
                                                                metric='accuracy_balanced')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_TP(y_train, y_pred_train),
                                                                        calculate_TP(y_validation, y_pred_val),
                                                                        calculate_TP(y_test, y_pred_test)),
                                                                metric='tp')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_TN(y_train, y_pred_train),
                                                                        calculate_TN(y_validation, y_pred_val),
                                                                        calculate_TN(y_test, y_pred_test)),
                                                                metric='tn')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_FP(y_train, y_pred_train),
                                                                        calculate_FP(y_validation, y_pred_val),
                                                                        calculate_FP(y_test, y_pred_test)),
                                                                metric='fp')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_FN(y_train, y_pred_train),
                                                                        calculate_FN(y_validation, y_pred_val),
                                                                        calculate_FN(y_test, y_pred_test)),
                                                                metric='fn')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_P(y_train),
                                                                        calculate_P(y_validation),
                                                                        calculate_P(y_test)),
                                                                metric='p')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_N(y_train),
                                                                        calculate_N(y_validation),
                                                                        calculate_N(y_test)),
                                                                metric='n')

        experiment_statistics = calculate_results_statistics(results=experiment_results)

        experiment_statistics['cv_seeds'] = [cv_seeds]

        return experiment_statistics, experiment_results
