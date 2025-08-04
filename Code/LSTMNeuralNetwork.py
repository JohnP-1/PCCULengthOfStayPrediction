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

class LSTMNeuralNetwork(nn.Module):
    def __init__(self,
                 input_dim,
                 embedding_dim,
                 output_dim,
                 n_classes,
                 hidden_dim,
                 n_layers,
                 batch_size,
                 learning_rate=0.01,
                 p_dropout=0.1,
                 bidirectional=False,
                 batch_first=True,
                 activation_type='PReLU',
                 loss_function='BCE',
                 data_type='static',
                 seed=42,
                 device='GPU'):
        super(LSTMNeuralNetwork, self).__init__()

        self.set_device(device)
        torch.manual_seed(seed)

        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.n_layers = n_layers
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.p_dropout = p_dropout
        self.bidirectional = bidirectional
        self.batch_first = batch_first
        self.data_type = data_type
        if bidirectional:
            self.D = 2
        else:
            self.D = 1

        # create the embedding layer
        self.embedding_layer = nn.Linear(input_dim, embedding_dim)
        if activation_type == 'PReLU':
            self.embedding_layer_activation = nn.PReLU()
        elif activation_type == 'LReLU':
            self.embedding_layer_activation = nn.LeakyReLU()

        self.embedding_layer_dropout = nn.Dropout(p_dropout)

        # Add the LSTM layer
        self.lstm_layer = nn.LSTM(embedding_dim,
                             hidden_dim,
                             num_layers=n_layers,
                             batch_first=self.batch_first,
                             bidirectional=self.bidirectional,
                             dropout=p_dropout)

        # Add the activation
        if activation_type == 'PReLU':
            self.lstm_layer_activation = nn.PReLU()
        elif activation_type == 'LReLU':
            self.lstm_layer_activation = nn.LeakyReLU()

        # Add an output layer
        self.output_layer = nn.Linear(hidden_dim, output_dim)

        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)

        if loss_function == 'BCE':
            self.criterion = torch.nn.BCEWithLogitsLoss(reduction='sum').to(self.device)
        elif loss_function == 'CE':
            self.criterion = torch.nn.CrossEntropyLoss.to(self.device)

        self.classes_ = -np.sort(-np.arange(0, n_classes))
        self.n_classes_ = n_classes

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
        for layer in self.children():
           if hasattr(layer, 'reset_parameters'):
               layer.reset_parameters()

    def forward(self, x):

        # Embedding layer
        x = self.embedding_layer(x)
        x = self.embedding_layer_activation(x)
        x = self.embedding_layer_dropout(x)

        # LSTM layers
        hidden = self.initialise_hidden(x.shape[0])
        x, hidden = self.lstm_layer(x, hidden)
        x = self.lstm_layer_activation(x)

        # Output layer
        x = self.output_layer(x)

        return x

    def initialise_hidden(self, batch_size):

        h_0 = torch.zeros((self.D * self.n_layers, batch_size, self.hidden_dim)).to(self.device)
        c_0 = torch.zeros((self.D * self.n_layers, batch_size, self.hidden_dim)).to(self.device)

        hidden = (h_0, c_0)

        return hidden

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
            loss = self.criterion(out, y.float())  # Compute the loss.
            loss.backward()  # Derive gradients.
            self.optimizer.step()  # Update parameters based on gradients.
            self.optimizer.zero_grad()  # Clear gradients.
    #
    def test_epoch(self, loader):
        self.eval()
        with torch.no_grad():
            loss = 0
            # loader = loader.to(self.device)
            for i, data in enumerate(loader):  # Iterate in batches over the training/test dataset.
                # print(f'Testing batch {i+1} of {len(loader)}, memory usage={torch.cuda.memory_usage(device=self.device)}')
                X = data[0].to(self.device)
                y = data[1].to(self.device)
                out = self.forward(X)
                # out = torch.flatten(out).to(self.device)
                # print(out)
                loss += self.criterion(out, y.float())

        return loss / len(loader)  # Return the loss

    def predict(self, X):
        self.eval()

        X = torch.tensor(X, dtype=torch.float).to(self.device)

        out = self.forward(X)
        out = torch.sigmoid(out)

        preds = out.detach().cpu().numpy().astype(np.int32)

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

    def cv_experiment(self, X_data,
                      y_data,
                      X_test,
                      y_test,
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

            idx_train, idx_validation = split(data=X_data, split=train_split, shuffle=True, seed=cv_seed)

            X_train = X_data.loc[idx_train, :]
            X_validation = X_data.loc[idx_validation, :]

            y_train = y_data.loc[idx_train, :]
            y_validation = y_data.loc[idx_validation, :]

            # print(len(X_train['NUMBER'].unique()), len(X_validation['NUMBER'].unique()), len(X_test['NUMBER'].unique()))

            n_train = X_train.shape[0]

            columns = list(X_train.columns)
            columns.remove('NUMBER')

            # Scale the X data
            scaler = StandardScaler().fit(X_train[columns])

            X_train[columns] = scaler.transform(X_train[columns])
            X_validation[columns] = scaler.transform(X_validation[columns])
            X_test[columns] = scaler.transform(X_test[columns])

            X_train, y_train = reshape_input(x_data=X_train, y_data=y_train)
            X_validation, y_validation = reshape_input(x_data=X_validation, y_data=y_validation)
            X_test, y_test = reshape_input(x_data=X_test, y_data=y_test)

            df = pd.DataFrame(y_train.detach().cpu().numpy().astype(np.int32)[0, :, :], columns=['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'])
            df.to_csv('train_orig.csv')
            df = pd.DataFrame(y_validation.detach().cpu().numpy().astype(np.int32)[0, :, :], columns=['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'])
            df.to_csv('val_orig.csv')
            df = pd.DataFrame(y_test.detach().cpu().numpy().astype(np.int32)[0, :, :], columns=['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'])
            df.to_csv('test_orig.csv')

            Dataset_train = CustomDataSet(X=X_train, y=y_train)
            Dataset_validation = CustomDataSet(X=X_validation, y=y_validation)

            loader_training = DataLoader(Dataset_train, batch_size=batch_size, shuffle=True, num_workers=6)
            loader_validation = DataLoader(Dataset_validation, batch_size=batch_size, shuffle=True, num_workers=6)

            # for i, data in enumerate(loader_training):
            #     print('Batch:')
            #     print(data[1].detach().cpu().numpy().astype(np.int32)[0, :, :])

            self.reset_parameters()

            self.train_model(loader_training,
                            loader_validation,
                            n_epochs=n_epochs,
                            update_freq=10,
                            verbose=True,
                            plotting=False,
                            save=False)

            y_pred_train = self.predict(X_train)
            y_pred_val = self.predict(X_validation)
            y_pred_test = self.predict(X_test)

            print(y_pred_train.shape, y_train.shape)
            print(y_pred_val.shape, y_validation.shape)
            print(y_pred_test.shape, y_test.shape)

            y_pred_train = self.reshape_preds(y_pred_train)
            y_pred_val = self.reshape_preds(y_pred_val)
            y_pred_test = self.reshape_preds(y_pred_test)

            df = pd.DataFrame(y_train.detach().cpu().numpy().astype(np.int32)[0, :, :], columns=['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'])
            df.to_csv('train_orig.csv')
            df = pd.DataFrame(y_validation.detach().cpu().numpy().astype(np.int32)[0, :, :], columns=['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'])
            df.to_csv('val_orig.csv')
            df = pd.DataFrame(y_test.detach().cpu().numpy().astype(np.int32)[0, :, :], columns=['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'])
            df.to_csv('test_orig.csv')

            y_train_reshape = self.reshape_preds(y_train.detach().cpu().numpy().astype(np.int32))
            y_validation_reshape = self.reshape_preds(y_validation.detach().cpu().numpy().astype(np.int32))
            y_test_reshape = self.reshape_preds(y_test.detach().cpu().numpy().astype(np.int32))

            print(y_pred_train.shape, y_train_reshape.shape)
            print(y_pred_val.shape, y_validation_reshape.shape)
            print(y_pred_test.shape, y_test_reshape.shape)

            df = pd.DataFrame(y_pred_train, columns=['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'])
            df.to_csv('train_pred.csv')
            df = pd.DataFrame(y_pred_val, columns=['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'])
            df.to_csv('val_pred.csv')
            df = pd.DataFrame(y_pred_test, columns=['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'])
            df.to_csv('test_pred.csv')

            df = pd.DataFrame(y_train.detach().cpu().numpy().astype(np.int32)[0, :, :], columns=['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'])
            df.to_csv('train_orig_after.csv')
            df = pd.DataFrame(y_validation.detach().cpu().numpy().astype(np.int32)[0, :, :], columns=['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'])
            df.to_csv('val_orig_after.csv')
            df = pd.DataFrame(y_test.detach().cpu().numpy().astype(np.int32)[0, :, :], columns=['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'])
            df.to_csv('test_orig_after.csv')

            df = pd.DataFrame(y_train_reshape, columns=['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'])
            df.to_csv('train_reshape.csv')
            df = pd.DataFrame(y_validation_reshape, columns=['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'])
            df.to_csv('val_reshape.csv')
            df = pd.DataFrame(y_test_reshape, columns=['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'])
            df.to_csv('test_reshape.csv')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(roc_auc_score(y_train_reshape,
                                                                                      y_pred_train,
                                                                                      average='weighted'),
                                                                        roc_auc_score(y_validation_reshape,
                                                                                      y_pred_val,
                                                                                      average='weighted'),
                                                                        roc_auc_score(y_test_reshape,
                                                                                      y_pred_test,
                                                                                      average='weighted')),
                                                                metric='roc_auc')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(f1_score(y_train_reshape,
                                                                                 y_pred_train,
                                                                                 pos_label=1,
                                                                                 average='weighted'),
                                                                        f1_score(y_validation_reshape,
                                                                                 y_pred_val,
                                                                                 pos_label=1,
                                                                                 average='weighted'),
                                                                        f1_score(y_test_reshape,
                                                                                 y_pred_test,
                                                                                 pos_label=1,
                                                                                 average='weighted')),
                                                                metric='f1')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(average_precision_score(y_train_reshape,
                                                                                                y_pred_train,
                                                                                                pos_label=1,
                                                                                                average='weighted'),
                                                                        average_precision_score(y_validation_reshape,
                                                                                                y_pred_val,
                                                                                                pos_label=1,
                                                                                                average='weighted'),
                                                                        average_precision_score(y_test_reshape,
                                                                                                y_pred_test,
                                                                                                pos_label=1,
                                                                                                average='weighted')),
                                                                metric='average_precision')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_precision(y_train_reshape, y_pred_train),
                                                                        calculate_precision(y_validation_reshape, y_pred_val),
                                                                        calculate_precision(y_test_reshape, y_pred_test)),
                                                                metric='precision')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_recall(y_train_reshape, y_pred_train),
                                                                        calculate_recall(y_validation_reshape, y_pred_val),
                                                                        calculate_recall(y_test_reshape, y_pred_test)),
                                                                metric='recall')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_specificity(y_train_reshape, y_pred_train),
                                                                        calculate_specificity(y_validation_reshape, y_pred_val),
                                                                        calculate_specificity(y_test_reshape, y_pred_test)),
                                                                metric='specificity')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_FNR(y_train_reshape, y_pred_train),
                                                                        calculate_FNR(y_validation_reshape, y_pred_val),
                                                                        calculate_FNR(y_test_reshape, y_pred_test)),
                                                                metric='fnr')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_FPR(y_train_reshape, y_pred_train),
                                                                        calculate_FPR(y_validation_reshape, y_pred_val),
                                                                        calculate_FPR(y_test_reshape, y_pred_test)),
                                                                metric='fpr')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_LR_positive(y_train_reshape, y_pred_train),
                                                                        calculate_LR_positive(y_validation_reshape, y_pred_val),
                                                                        calculate_LR_positive(y_test_reshape, y_pred_test)),
                                                                metric='lr_positive')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_LR_negative(y_train_reshape, y_pred_train),
                                                                        calculate_LR_negative(y_validation_reshape, y_pred_val),
                                                                        calculate_LR_negative(y_test_reshape, y_pred_test)),
                                                                metric='lr_negative')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_accuracy(y_train_reshape, y_pred_train),
                                                                        calculate_accuracy(y_validation_reshape, y_pred_val),
                                                                        calculate_accuracy(y_test_reshape, y_pred_test)),
                                                                metric='accuracy')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_balancedaccuracy(y_train_reshape, y_pred_train),
                                                                        calculate_balancedaccuracy(y_validation_reshape, y_pred_val),
                                                                        calculate_balancedaccuracy(y_test_reshape, y_pred_test)),
                                                                metric='accuracy_balanced')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_TP(y_train_reshape, y_pred_train),
                                                                        calculate_TP(y_validation_reshape, y_pred_val),
                                                                        calculate_TP(y_test_reshape, y_pred_test)),
                                                                metric='tp')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_TN(y_train_reshape, y_pred_train),
                                                                        calculate_TN(y_validation_reshape, y_pred_val),
                                                                        calculate_TN(y_test_reshape, y_pred_test)),
                                                                metric='tn')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_FP(y_train_reshape, y_pred_train),
                                                                        calculate_FP(y_validation_reshape, y_pred_val),
                                                                        calculate_FP(y_test_reshape, y_pred_test)),
                                                                metric='fp')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_FN(y_train_reshape, y_pred_train),
                                                                        calculate_FN(y_validation_reshape, y_pred_val),
                                                                        calculate_FN(y_test_reshape, y_pred_test)),
                                                                metric='fn')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_P(y_train_reshape),
                                                                        calculate_P(y_validation_reshape),
                                                                        calculate_P(y_test_reshape)),
                                                                metric='p')

            experiment_results = update_experiment_results_dict(results=experiment_results,
                                                                scores=(calculate_N(y_train_reshape),
                                                                        calculate_N(y_validation_reshape),
                                                                        calculate_N(y_test_reshape)),
                                                                metric='n')

        experiment_statistics = calculate_results_statistics(results=experiment_results)

        experiment_statistics['cv_seeds'] = [cv_seeds]

        return experiment_statistics, experiment_results

    def reshape_preds(self, preds):

        # preds = preds.transpose(1, 2, 0)
        preds = preds.reshape((-1, preds.shape[2]))

        return preds




