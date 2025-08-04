import darts
import pandas as pd
import numpy as np
import random
from sklearn.impute import SimpleImputer
import copy
import torch
from sklearn.preprocessing import StandardScaler
from helper_functions import *


class IterativeImputerClass:

    def __init__(self,
                 estimator,
                 estimator_type,
                 missing_values=np.nan,
                 sample_posterior=False,
                 max_iter=10,
                 tol=1e-3,
                 initial_strategy='mean',
                 imputation_order='ascending',
                 inducing_points=False,
                 frac_inducing=0.05,
                 tensor_input=False,
                 early_stopping=True,
                 verbose=0,
                 random_state=None):

        self.estimator_ = estimator
        self.estimator_type_ = estimator_type
        self.initial_imputer_ = SimpleImputer(missing_values=missing_values,
                                              strategy=initial_strategy,
                                              keep_empty_features=True)
        self.tol_ = tol
        self.early_stopping_ = early_stopping
        self.sample_posterior_ = sample_posterior
        self.max_iter_ = max_iter
        self.imputation_order_ = imputation_order
        self.inducing_points_ = inducing_points
        self.frac_inducing_ = frac_inducing
        self.tensor_input_ = tensor_input
        self.verbose_ = verbose
        self.random_state_ = random_state

        self.fitted_estimators_ = {}
        self.columns_ordered_ = []

        self.scaler_ = StandardScaler()

        random.seed(self.random_state_)
        np.random.seed(self.random_state_)

    def _fit_or_transform(self, X, X_val=None, X_cov=None, X_val_cov=None, fit=True):
        '''

        :param X: Must be a DataFrame
        :return:
        '''

        # print('In function 1:', X.index)

        if X.shape[1] == 1:
            return X
        else:
            # Create a dictionary containing the estimator for each column to use with the transform method if required
            if fit:
                for column in X.columns:
                    self.fitted_estimators_[column] = copy.deepcopy(self.estimator_)

            # Determine the order of columns to be imputed
            self.columns_ordered_ = []
            columns_missing_data = []
            for column in X.columns:
                self.columns_ordered_.append(column)
                columns_missing_data.append(X[np.isnan(X[column]) == True].shape[0]/X.shape[0])

            if self.imputation_order_ == 'ascending':
                reverse=False
            else:
                reverse=True

            self.columns_ordered_ = [x for _, x in sorted(zip(columns_missing_data, self.columns_ordered_), reverse=reverse)]

            # Create a mask detailing the locations of missing values

            X_mask = X.isna()

            # Perform the initial imputation to remove missing values
            X = pd.DataFrame(self.initial_imputer_.fit_transform(X), columns=X.columns, index=X.index)

            if X_val is not None:
                X_val = pd.DataFrame(self.initial_imputer_.fit_transform(X_val), columns=X_val.columns, index=X_val.index)

            # intialise data at previous iteration for tolerance calculation

            X = pd.DataFrame(self.scaler_.fit_transform(X), columns=X.columns, index=X.index)
            X_prev = X.copy()

            if X_cov is not None:
                X_cov = X_cov.fillna(X_cov.median())

            # Conduct fitting procedure
            fitting = True
            current_iter = 1
            current_tol = 1

            while fitting:
                # Predict the missing values for each column
                for column in self.columns_ordered_:
                    # print(f'Iteration = {current_iter}, column = {column}')
                    feature_columns = list(X.columns)
                    # remove the target column from the features
                    feature_columns.remove(column)
                    target_column = column
                    input_data = X[feature_columns].astype(np.float32).values
                    if X_cov is not None:
                        # print('Before:', input_data.shape, X_cov.shape)
                        input_data = np.hstack((input_data, X_cov.astype(np.float32).values))
                        # print('After:', input_data.shape)

                    target_data = X[target_column].astype(np.float32).values
                    if self.estimator_type_ == 'fnn':
                        target_data = np.expand_dims(target_data, axis=1)
                    if fit:
                        if self.inducing_points_:
                            idxs = list(X.index)
                            n_idx = int(len(idxs)*self.frac_inducing_)
                            random.shuffle(idxs)
                            inducing_points = torch.Tensor(X.loc[idxs[:n_idx], feature_columns].values)
                            inducing_points = inducing_points.type(torch.float)
                            self.fitted_estimators_[column].set_params(module__inducing_points=inducing_points)

                        # print(input_data.shape, target_data.shape)
                        if X_val is not None:
                            input_data_val = X_val[feature_columns].astype(np.float32).values
                            if X_cov is not None:
                                # print('Before:', input_data.shape, X_cov.shape)
                                input_data_val = np.hstack((input_data_val, X_val_cov.astype(np.float32).values))
                            target_data_val = X_val[target_column].astype(np.float32).values
                            eval_set = [(input_data_val, target_data_val.reshape((-1, 1)))]
                            # print(np.isnan(input_data_val).any(), np.isnan(target_data_val).any())
                            # print(input_data.shape, target_data.shape, input_data_val.shape, target_data_val.shape)
                            self.fitted_estimators_[column].fit(X=input_data,
                                                                y=target_data,
                                                                eval_set=eval_set,
                                                                verbose=False)
                        else:
                            # print(input_data.shape, target_data.shape)
                            self.fitted_estimators_[column].fit(X=input_data,
                                                                y=target_data)

                    input_data[input_data == -np.inf] = 0
                    input_data[input_data == np.inf] = 0
                    preds = self.fitted_estimators_[column].predict(X=input_data)
                    if self.estimator_type_ == 'fnn':
                        preds = preds.squeeze()

                    #This now needs checking!!!!!!!!!!!!!!!!
                    preds = pd.Series(preds, index=X.index)
                    # This line needs checking
                    X.loc[X_mask[X_mask[column]==True].index, column] = preds[X_mask[X_mask[column]==True].index]

                current_iter += 1
                if current_iter > self.max_iter_:
                    fitting = False

                current_tol = np.max(np.abs(X.values - X_prev.values))/np.max(np.abs(X.mask(X_mask, other=0).values))

                if self.early_stopping_:
                    # check if below tolerence for early stopping
                    if np.max(np.abs(X.values - X_prev.values))/np.max(np.abs(X.mask(X_mask, other=0).values)) < self.tol_:
                        fitting = False

                X_prev = X.copy()

            X = pd.DataFrame(self.scaler_.inverse_transform(X), columns=X.columns, index=X.index)
            # print('In function 4:', X.index)
            return X

    def fit(self, X_train, X_val=None, X_cov=None, X_val_cov=None):
        return self._fit_or_transform(X_train, fit=True, X_val=X_val, X_cov=X_cov, X_val_cov=X_val_cov)

    def transform(self, X, X_cov=None):
        return self._fit_or_transform(X, X_cov=X_cov, fit=False)

    def fit_transform(self, X, X_val=None, X_cov=None, X_val_cov=None):
        _ = self._fit_or_transform(X, fit=True, X_val=X_val, X_cov=X_cov, X_val_cov=X_val_cov)
        return self._fit_or_transform(X, X_cov=X_cov, fit=False)

class IterativeImputerTimeSeriesClass:

    def __init__(self,
                 estimator,
                 estimator_type,
                 missing_values=np.nan,
                 sample_posterior=False,
                 max_iter=10,
                 tol=1e-3,
                 lags=25,
                 initial_strategy='mean',
                 imputation_order='ascending',
                 early_stopping=True,
                 impute_short=False,
                 impute_short_length=1,
                 verbose=False,
                 random_state=None):

        self.estimator_ = estimator
        self.estimator_type_ = estimator_type
        self.initial_imputer_ = SimpleImputer(missing_values=missing_values,
                                              strategy=initial_strategy,
                                              keep_empty_features=True)
        self.tol_ = tol
        self.early_stopping_ = early_stopping
        self.sample_posterior_ = sample_posterior
        self.max_iter_ = max_iter
        self.imputation_order_ = imputation_order
        self.verbose_ = verbose
        self.random_state_ = random_state
        self.lags = lags
        self.impute_short = impute_short
        self.impute_short_length = impute_short_length

        self.fitted_estimators_ = {}
        self.columns_ordered_ = []

        self.scaler_ = StandardScaler()

        random.seed(self.random_state_)
        np.random.seed(self.random_state_)

    def _fit_or_transform(self, X, X_val=None, X_cov=None, X_val_cov=None, fit=True):
        '''

        :param X: Must be a DataFrame
        :return:
        '''

        # print('In function 1:', X.index)

        if X.shape[1] == 1:
            return X
        else:
            # Create a dictionary containing the estimator for each column to use with the transform method if required
            if fit:
                for column in X.columns:
                    self.fitted_estimators_[column] = copy.deepcopy(self.estimator_)

            # Determine the order of columns to be imputed
            self.columns_ordered_ = []
            columns_missing_data = []
            for column in X.columns:
                self.columns_ordered_.append(column)
                columns_missing_data.append(X[np.isnan(X[column]) == True].shape[0]/X.shape[0])

            if self.imputation_order_ == 'ascending':
                reverse=False
            else:
                reverse=True

            self.columns_ordered_ = [x for _, x in sorted(zip(columns_missing_data, self.columns_ordered_), reverse=reverse)]

            # collect the initial X index so this can be used to resset the index at the end
            X_index_initial = X.copy().index
            X_cov_initial = X.copy().index
            # print('X_index', X_index_initial)

            X = X.reset_index(drop=True)
            X_cov = X_cov.reset_index(drop=True)

            # Create a mask detailing the locations of missing values
            X_mask = X.isna()

            # Create a mask dictionary, indicating missing value chunks with their locations and their length
            X_mask_chunks = {}
            X_mask_short_chunks = {}
            for column in self.columns_ordered_:
                chunks = list(find_nan_chunks(data=X, column=column, n_cutt_off=1))
                X_mask_chunks[column] = []
                X_mask_short_chunks[column] = []
                for chunk in chunks:
                    if self.impute_short is False:
                        if chunk[1] > self.impute_short_length:
                            X_mask_chunks[column].append(chunk)
                        else:
                            X_mask_short_chunks[column].append(chunk)
                    else:
                        X_mask_chunks[column].append(chunk)

                # If impute short is false then these will be filled using simple linear interpolation
                for chunk in X_mask_short_chunks[column]:
                    if chunk[0] != 0 and chunk[0] != X.shape[0]-1:
                        # print('Case 1: ', chunk, X.loc[chunk[0]-1:chunk[0]+chunk[1], column])
                        X.loc[chunk[0], column] = np.nanmean(X.loc[chunk[0]-1:chunk[0]+chunk[1], column])
                    else:
                        if chunk[0] == 0:
                            X.loc[chunk[0], column] = X.loc[chunk[0] + chunk[1], column]
                            # print('Case 2: ', chunk, X.loc[chunk[0] + chunk[1], column])
                        else:
                            # print(chunk, X.shape)
                            # print('Case 3: ', chunk, X.loc[chunk[0]:, column])
                            X.loc[chunk[0], column] = X.loc[chunk[0]-1, column]
                            # print('Case 3: ', chunk, X.loc[chunk[0]-1, column])

            # Perform the initial imputation to remove missing values
            X = pd.DataFrame(self.initial_imputer_.fit_transform(X), columns=X.columns, index=X.index)
            # X_cov = pd.DataFrame(self.initial_imputer_.fit_transform(X_cov), columns=X_cov.columns, index=X_cov.index)

            # intialise data at previous iteration for tolerance calculation

            X = pd.DataFrame(self.scaler_.fit_transform(X), columns=X.columns, index=X.index)
            X_prev = X.copy()

            if X_cov is not None:
                X_cov = X_cov.fillna(np.nanmedian(X_cov))

            # Conduct fitting procedure
            fitting = True
            current_iter = 1
            current_tol = 1

            while fitting:
                if self.verbose_:
                    print(f'Entering Fitting loop ... Fitting = {fitting}')
                if fit:
                    for column in X.columns:
                        self.fitted_estimators_[column] = copy.deepcopy(self.estimator_)

                # Predict the missing values for each column
                for column in self.columns_ordered_:
                    feature_columns = list(X.columns)
                    # remove the target column from the features
                    feature_columns.remove(column)
                    target_column = column
                    input_data = X[feature_columns].astype(np.float32)
                    target_data = X[target_column].astype(np.float32)
                    if X_cov is not None:
                        input_data = pd.concat([input_data, X_cov.astype(np.float32)], axis=1)
                    self.fitted_estimators_[column] = copy.deepcopy(self.estimator_)

                    #Fit the model
                    if fit:
                        chunks = X_mask_chunks[column]
                        for i, chunk in enumerate(chunks):
                            lags = self.lags
                            if chunk[0] > (lags + chunk[1]):
                                # print(chunk)
                                past_covariates = input_data.iloc[:chunk[0]-1, :].copy()
                                y_series = target_data.iloc[:chunk[0]-1].copy()
                                past_covariates = past_covariates.replace([np.inf, -np.inf], np.nanmedian(past_covariates))
                                y_series = y_series.replace([np.inf, -np.inf], np.nanmedian(y_series))
                                past_covariates = darts.TimeSeries.from_dataframe(past_covariates)
                                y_series = darts.TimeSeries.from_series(y_series)

                                self.fitted_estimators_[column]._output_chunk_length = chunk[1]
                                self.fitted_estimators_[column].fit(series=y_series,
                                                                    past_covariates=past_covariates)

                                preds = self.fitted_estimators_[column].predict(n=chunk[1],
                                                                                series=y_series,
                                                                                past_covariates=past_covariates)

                                target_data.iloc[chunk[0]:chunk[0]+chunk[1]] = np.squeeze(preds.values())
                                self.fitted_estimators_[column] = copy.deepcopy(self.estimator_)
                            else:
                                target_data.iloc[chunk[0]:chunk[0]+chunk[1]] = np.nanmean(target_data.values)
                                self.fitted_estimators_[column] = copy.deepcopy(self.estimator_)

                    input_data[input_data == -np.inf] = 0
                    input_data[input_data == np.inf] = 0

                    for chunk in X_mask_chunks[column]:
                        lags = self.lags
                        if chunk[0] > (lags + chunk[1]):
                            past_covariates = input_data.copy()
                            y_series = target_data.copy()
                            past_covariates = past_covariates.replace([np.inf, -np.inf], np.nanmedian(past_covariates))
                            past_covariates = past_covariates.fillna(np.nanmedian(past_covariates))
                            y_series = y_series.replace([np.inf, -np.inf], np.nanmedian(y_series))
                            past_covariates = darts.TimeSeries.from_dataframe(past_covariates)
                            y_series = darts.TimeSeries.from_series(y_series)
                            self.fitted_estimators_[column]._output_chunk_length = chunk[1]
                            self.fitted_estimators_[column].fit(series=y_series,
                                                                past_covariates=past_covariates)

                            past_covariates = input_data.iloc[:chunk[0] - 1, :].copy()
                            y_series = target_data.iloc[:chunk[0] - 1].copy()
                            past_covariates = past_covariates.replace([np.inf, -np.inf], np.nanmedian(past_covariates))
                            y_series = y_series.replace([np.inf, -np.inf], np.nanmedian(y_series))
                            past_covariates = darts.TimeSeries.from_dataframe(past_covariates)
                            y_series = darts.TimeSeries.from_series(y_series)
                            preds = self.fitted_estimators_[column].predict(n=chunk[1],
                                                                            series=y_series,
                                                                            past_covariates=past_covariates)

                            preds = np.squeeze(preds.values())

                            self.fitted_estimators_[column] = copy.deepcopy(self.estimator_)

                        else:
                            # print('Loop 2')
                            preds = np.nanmean(target_data.values)
                            preds = preds * np.ones(chunk[1])
                            # print(preds.shape)

                        X.loc[chunk[0]:chunk[0] + chunk[1]-1, column] = preds

                current_iter += 1
                if current_iter > self.max_iter_:
                    fitting = False

                current_tol = np.max(np.abs(X.values - X_prev.values))/np.max(np.abs(X.mask(X_mask, other=0).values))

                if self.early_stopping_:
                    # check if below tolerence for early stopping
                    if np.max(np.abs(X.values - X_prev.values))/np.max(np.abs(X.mask(X_mask, other=0).values)) < self.tol_:
                        fitting = False

                if self.verbose_:
                    print(f'Current iteration = {current_iter-1}, Tolerance = {self.tol_}, Current Tolerance = {current_tol:.5f}, Early_stopping flag = {self.early_stopping_}, Early stopping = {np.max(np.abs(X.values - X_prev.values))/np.max(np.abs(X.mask(X_mask, other=0).values)) < self.tol_}, Fitting = {fitting}')

                X_prev = X.copy()

            X = pd.DataFrame(self.scaler_.inverse_transform(X), columns=X.columns, index=X_index_initial)

            return X

    def fit(self, X_train, X_val=None, X_cov=None, X_val_cov=None):
        return self._fit_or_transform(X_train, fit=True, X_val=X_val, X_cov=X_cov, X_val_cov=X_val_cov)

    def transform(self, X, X_cov=None):
        return self._fit_or_transform(X, X_cov=X_cov, fit=False)

    def fit_transform(self, X, X_val=None, X_cov=None, X_val_cov=None):
        _ = self._fit_or_transform(X, fit=True, X_val=X_val, X_cov=X_cov, X_val_cov=X_val_cov)
        return self._fit_or_transform(X, X_cov=X_cov, fit=False)