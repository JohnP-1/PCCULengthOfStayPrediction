import numpy as np
import pandas as pd
import copy
from tqdm import tqdm
import os.path as path
import sys
sys.path.insert(0, '')
from helper_functions import *
from DataLoader import *
from LSTMBasedFunctions import *
import xgboost as xgb
from sklearn.neighbors import KNeighborsClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from skorch import NeuralNetBinaryClassifier
from FullyConnectedNN import ClassificationModule


class HierarchicalModelBase:

    def __init__(self,
                 model_types,
                 physiology_columns,
                 n_experiments=10,
                 n_cv=5,
                 seed=10):
        self.physiology_columns = physiology_columns
        self.measurement_matrix = None
        self.n_experiments = n_experiments
        self.seed = seed
        self.n_cv = n_cv
        self.clfs = {}
        self.model_types = model_types
        self.model_hyperparameters_optimisation = {}
        self.model_hyperparameters_final = {}
        self.models = {}
        self.top_model_AUCs = {}
        self.model_type = 'heirarchical'

        self.initialise_optimisation_space()

    def initialise_optimisation_space(self):

        for model_type in self.model_types:
            ExperimentsObj = Experiments(n_experiments=self.n_experiments,
                                         seed=self.seed)
            if model_type == 'logistic_regression':
                ExperimentsObj.add_hyperparameter(name='C',
                                                  low=None,
                                                  high=None,
                                                  values=[1e-4, 10e-2, 10e-0, 10e2],
                                                  # values=[1e-3, 10e-2, 10e-1, 10e-0, 10e1, 10e2, 10e3],
                                                  n_levels=3,
                                                  param_type='values')

                ExperimentsObj.add_hyperparameter(name='l1_ratio',
                                                  low=None,
                                                  high=None,
                                                  values=[0, 0.25, 0.5, 0.75, 1],
                                                  n_levels=3,
                                                  param_type='values')

                ExperimentsObj.add_hyperparameter(name='penalty',
                                                  low=None,
                                                  high=None,
                                                  values=['elasticnet'],
                                                  n_levels=3,
                                                  param_type='values')

                ExperimentsObj.add_hyperparameter(name='solver',
                                                  low=None,
                                                  high=None,
                                                  values=['saga'],
                                                  n_levels=3,
                                                  param_type='values')

                ExperimentsObj.add_hyperparameter(name='class_weight',
                                                  low=0,
                                                  high=1,
                                                  values=['balanced'],
                                                  n_levels=3,
                                                  param_type='values')

                ExperimentsObj.add_hyperparameter(name='random_state',
                                                  low=0,
                                                  high=1,
                                                  values=[self.seed],
                                                  n_levels=3,
                                                  param_type='values')

                ExperimentsObj.add_hyperparameter(name='max_iter',
                                                  low=None,
                                                  high=1,
                                                  values=[10000],
                                                  n_levels=None,
                                                  param_type='values')

                # ExperimentsObj.generate_experiments(search_type='random')
                ExperimentsObj.generate_experiments(search_type='grid')
            elif model_type == 'XGBoost':
                ExperimentsObj.add_hyperparameter(name='n_estimators',
                                                  low=5,
                                                  high=250,
                                                  values=[125, 250, 500],
                                                  n_levels=3,
                                                  param_type='values')

                ExperimentsObj.add_hyperparameter(name='max_depth',
                                                  low=1,
                                                  high=50,
                                                  values=[5, 25, 50],
                                                  n_levels=3,
                                                  param_type='values')

                ExperimentsObj.add_hyperparameter(name='learning_rate',
                                                  low=-3,
                                                  high=0,
                                                  values=[0.001, 0.01],
                                                  n_levels=3,
                                                  param_type='values')

                ExperimentsObj.add_hyperparameter(name='reg_lambda',
                                                  low=-3,
                                                  high=3,
                                                  values=[0.1, 1, 10],
                                                  n_levels=3,
                                                  param_type='values')

                # ExperimentsObj.generate_experiments(search_type='random')
                ExperimentsObj.generate_experiments(search_type='grid')
            elif model_type == 'knn':
                ExperimentsObj.add_hyperparameter(name='n_neighbors',
                                                  low=3,
                                                  high=15,
                                                  values=None,
                                                  n_levels=3,
                                                  param_type='int')

                ExperimentsObj.add_hyperparameter(name='weights',
                                                  low=None,
                                                  high=None,
                                                  values=['uniform', 'distance'],
                                                  n_levels=2,
                                                  param_type='values')

                ExperimentsObj.generate_experiments(search_type='grid')
            elif model_type == 'naive_bayes':
                ExperimentsObj.generate_experiments(search_type='random')
            elif model_type == 'svm':
                ExperimentsObj.add_hyperparameter(name='C',
                                                  low=None,
                                                  high=None,
                                                  values=[1e-3, 10e-2, 10e-1, 10e-0, 10e1, 10e2, 10e3],
                                                  n_levels=3,
                                                  param_type='values')

                ExperimentsObj.add_hyperparameter(name='kernel',
                                                  low=None,
                                                  high=None,
                                                  values=['rbf', 'sigmoid'],
                                                  n_levels=3,
                                                  param_type='values')

                ExperimentsObj.add_hyperparameter(name='gamma',
                                                  low=None,
                                                  high=None,
                                                  values=['auto', 'scale'],
                                                  n_levels=3,
                                                  param_type='values')

                ExperimentsObj.add_hyperparameter(name='class_weight',
                                                  low=0,
                                                  high=1,
                                                  values=['balanced'],
                                                  n_levels=3,
                                                  param_type='values')

                ExperimentsObj.add_hyperparameter(name='probability',
                                                  low=0,
                                                  high=1,
                                                  values=[True],
                                                  n_levels=3,
                                                  param_type='values')

                # ExperimentsObj.generate_experiments(search_type='random')
                ExperimentsObj.generate_experiments(search_type='grid')

            self.model_hyperparameters_optimisation[model_type] = ExperimentsObj

        for physiology_col in self.physiology_columns:
            self.top_model_AUCs[physiology_col] = 0
            self.models[physiology_col] = None

    def fit(self, data_sets, models):
        pass

    def filter_data(self, physiology_column):
        pass

    def determine_measurement_matrix(self):
        '''
        Method used to identify whether patients have specific measurements:

        @return: Dataframe: Binary matrix indicating if a patient has a matrix, columns are the physiology measurements
        and the indexes are the patient_ids.
        '''

        demographic_path = ''
        physiology_path = ''

        #Loading the physiology data
        data_demographic = pd.read_csv(path.join(demographic_path, 'Demographics_combined.csv'))

        #Loading the physiology data, this loads all patients in advance to improve run time
        data_X = load_selection_data(data_demographic, filepath=physiology_path, verbosity=False)

        measurement_matrix = []
        for patient_id in data_X['NUMBER'].unique():
            data_truncated = data_X[(data_X['HOURS'] <= 24) & (data_X['NUMBER'] == patient_id)]
            columns = []
            measurements = []
            for physiology_column in self.physiology_columns:
                physiology_measurement = 1
                if (data_truncated[physiology_column] == 0).all():
                    physiology_measurement = 0
                if (data_truncated[physiology_column] == data_truncated[physiology_column].iloc[0]).all():
                    physiology_measurement = 0
                if data_truncated[physiology_column].isnull().all():
                    physiology_measurement = 0
                columns.append(physiology_column)
                measurements.append(physiology_measurement)
            measurement_matrix.append(pd.DataFrame([measurements],
                                                   columns=columns,
                                                   index=[patient_id]))

        self.measurement_matrix = pd.concat(measurement_matrix, axis=0)

    def filter_columns(self, data, physiology_column):

        # First filter the columns
        columns_non_pys = []
        columns_filt = []
        for column in data.columns:
            if physiology_column in column:
                columns_filt.append(column)
            if column.split('_')[0] not in self.physiology_columns:
                columns_non_pys.append(column)

        columns_filt += columns_non_pys

        return columns_filt

    def optimise(self, X_train_list, y_train_list, X_val_list, y_val_list):

        # for z, physiology_column in enumerate(self.physiology_columns):
        for physiology_column in tqdm(self.physiology_columns, desc="Optimising Heirarchical Model", leave=False, colour='green',ncols=80):

            columns_filt = self.filter_columns(data=X_train_list[0],
                                               physiology_column=physiology_column)

            #Next filter patients who have data for this physiology
            idxs = self.measurement_matrix[self.measurement_matrix[physiology_column]==1].index

            X_train_filt_list = []
            X_val_filt_list = []

            y_train_filt_list = []
            y_val_filt_list = []
            scale_pos_weight_list = []

            for i in range(len(X_train_list)):
                idxs_train = sorted(list(set(idxs).intersection(list(X_train_list[i].index))))
                idxs_val = sorted(list(set(idxs).intersection(list(X_val_list[i].index))))

                X_train_filt_list.append(X_train_list[i].loc[idxs_train, columns_filt])
                y_train_filt_list.append(y_train_list[i].loc[idxs_train, :])

                X_val_filt_list.append(X_val_list[i].loc[idxs_val, columns_filt])
                y_val_filt_list.append(y_val_list[i].loc[idxs_val, :])

                scale_pos_weight_list.append(y_train_list[i][y_train_list[i] == 0].shape[0] / y_train_list[i][y_train_list[i] == 1].shape[0])

            # filter data  on physiology column and only include patients with that data
            for model_type in self.model_types:
                experiments = self.model_hyperparameters_optimisation[model_type]
                for experiment in range(experiments.n_experiments):
                # for experiment in tqdm(range(experiments.n_experiments), desc="Experiments",
                #                               leave=False, colour='green', ncols=80):
                # for experiment in range(self.n_experiments):

                    # print(physiology_column, experiment)

                    # fit the models for each model type and assess
                    ### Create the classifier ###
                    # These parameters are used for logging purposes
                    parameters = experiments.generate_parameters(n=experiment)
                    parameters['n_epochs_stop'] = [[]]
                    parameters['seed'] = [self.seed]

                    # print(parameters)

                    # These parameters are used to control the sklearn model
                    parameters_model = experiments.generate_parameters_sklearn(n=experiment)
                    parameters_model_orig = deepcopy(parameters_model)

                    auroc_list = []
                    clfs = {}
                    for n in range(len(X_train_filt_list)):

                        clf = self.create_model(experiment=experiment,
                                                experiments=experiments,
                                                model_type=model_type,
                                                n=n,
                                                parameters=parameters,
                                                parameters_model=parameters_model,
                                                scale_pos_weight_list=scale_pos_weight_list,
                                                X_train_filt_list=X_train_filt_list)

                        clf = self.fit_internal_model(clf=clf,
                                                      model_type=model_type,
                                                      n=n,
                                                      parameters=parameters,
                                                      parameters_model=parameters_model,
                                                      X_train_filt_list=X_train_filt_list,
                                                      y_train_filt_list=y_train_filt_list,
                                                      X_val_filt_list=X_val_filt_list,
                                                      y_val_filt_list=y_val_filt_list)

                        clfs[n] = clf
                        y_score = clf.predict_proba(X_val_filt_list[n])
                        y_pred = clf.predict(X_val_filt_list[n])

                        auroc_list.append(roc_auc_score(y_val_filt_list[n], y_score[:, 1]))

                    if np.mean(auroc_list) > self.top_model_AUCs[physiology_column]:

                        # print(physiology_column, model_type, np.mean(auroc_list))
                        self.top_model_AUCs[physiology_column] = np.mean(auroc_list)

                        X_filt = pd.concat([X_train_filt_list[0], X_val_filt_list[0]], axis=0)
                        y_filt = pd.concat([y_train_filt_list[0], y_val_filt_list[0]], axis=0)

                        self.models[physiology_column] = clfs

    def fit_internal_model(self,
                           clf,
                           model_type,
                           n,
                           parameters,
                           parameters_model,
                           X_train_filt_list,
                           y_train_filt_list,
                           X_val_filt_list=[],
                           y_val_filt_list=[]):

        ### Train the model with/without early stopping ###
        if model_type == 'XGBoost_earlystopping':
            eval_set = [(X_val_filt_list[n], y_val_filt_list[n])]
            clf.fit(X_train_filt_list[n], y_train_filt_list[n], eval_set=eval_set, verbose=False)
            parameters['n_epochs_stop'][0].append(clf.best_iteration)
            # parameters_model['early_stopping_rounds'] = 25
            parameters_model['n_estimators'] = clf.best_iteration
            del parameters_model['early_stopping_rounds']
            clf = xgb.XGBClassifier(**parameters_model)
            clf.fit(X_train_filt_list[n], y_train_filt_list[n], verbose=True)
        elif model_type == 'XGBoost':
            clf.fit(X=X_train_filt_list[n].reset_index(drop=True),
                    y=y_train_filt_list[n].values.ravel())
            # clf.fit(X_train_filt_list[n].reset_index(drop=True),
            #         y_train_filt_list[n].reset_index(drop=True))
        elif model_type == 'fcnn':
            clf.fit(X=X_train_filt_list[n].astype(np.float32).values,
                    y=y_train_filt_list[n].values.ravel().astype(np.float32))
        else:
            clf.fit(X=X_train_filt_list[n].reset_index(drop=True),
                    y=y_train_filt_list[n].values.ravel())

        return clf

    def create_model(self,
                     experiment,
                     experiments,
                     model_type,
                     n,
                     parameters,
                     parameters_model,
                     scale_pos_weight_list,
                     X_train_filt_list):

        if model_type == 'XGBoost':

            ### Specify the extra XGBoost model parameters needed for training ###
            parameters_model['scale_pos_weight'] = scale_pos_weight_list[n]
            parameters_model['tree_method'] = 'gpu_hist'
            parameters_model['eval_metric'] = 'auc'
            parameters_model['max_bin'] = 256
            parameters_model['gpu_id'] = 0
            parameters_model['random_state'] = self.seed
            parameters_model['verbosity'] = 0
            parameters_model['n_estimators'] = experiments.experiments['n_estimators'][experiment]
            clf_xgboost = xgb.XGBClassifier(**parameters_model)
            clf = CalibratedClassifierCV(clf_xgboost)
        elif model_type == 'XGBoost_earlystopping':
            ### Specify the extra XGBoost model parameters needed for training ###
            parameters_model['scale_pos_weight'] = scale_pos_weight_list[n]
            parameters_model['tree_method'] = 'gpu_hist'
            parameters_model['eval_metric'] = 'auc'
            parameters_model['max_bin'] = 256
            parameters_model['gpu_id'] = 0
            parameters_model['random_state'] = self.seed
            parameters_model['verbosity'] = 0
            parameters_model['n_estimators'] = experiments.experiments['n_estimators'][experiment]
            parameters_model['early_stopping_rounds'] = 10
            clf_xgboost = xgb.XGBClassifier(**parameters_model)
            clf = CalibratedClassifierCV(clf_xgboost)
        elif model_type == 'logistic_regression':
            # parameters_model['max_iter'] = 1000
            clf_logisticregression = LogisticRegression(**parameters_model)
            clf = CalibratedClassifierCV(clf_logisticregression)
        elif model_type == 'gaussian_process':
            kernel = ConstantKernel(parameters_model['c'], (1e-10, 1e10)) * RBF(parameters_model['l'],
                                                                                length_scale_bounds=(
                                                                                    1e-10, 1e10))
            parameters_model['kernel'] = kernel
            del parameters_model['l']
            del parameters_model['c']
            clf = GaussianProcessClassifier(**parameters_model)
        elif model_type == 'svm':
            clf_svm = SVC(**parameters_model)
            clf = CalibratedClassifierCV(clf_svm)
        elif model_type == 'knn':
            clf_knn = KNeighborsClassifier(**parameters_model)
            clf = CalibratedClassifierCV(clf_knn)
        elif model_type == 'naive_bayes':
            clf = GaussianNB(**parameters_model)
        elif model_type == 'fcnn':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            parameters_model['input_dim'] = X_train_filt_list[n].shape[1]
            lr = parameters['lr'][0]
            max_epochs = parameters['max_epochs'][0]

            del parameters_model['lr']
            del parameters_model['max_epochs']

            ClassificationModuleObj = ClassificationModule(**parameters_model)
            callbacks = []

            clf_fcnn = NeuralNetBinaryClassifier(
                ClassificationModuleObj,
                criterion=torch.nn.BCEWithLogitsLoss,
                optimizer=torch.optim.Adam,
                max_epochs=max_epochs,
                lr=lr,
                device=device,
                callbacks=callbacks,
                verbose=0
            )
            clf = CalibratedClassifierCV(clf_fcnn)

        return clf

    def calculate_feature_matrix(self, data_X):

        feature_matrices = self.calculate_feature_matrices(data_X)

        feature_matrix = pd.concat(feature_matrices, axis=1)

        return feature_matrix

    def calculate_feature_matrices(self, data_X):

        # data_X = data_X.set_index('NUMBER')

        # Create a list of the available physiology columns
        physiology_cols = list(self.models.keys())

        # Create a DataFrame to store all the predictions from the first stage
        predictions = pd.DataFrame(0, index=data_X.index, columns=physiology_cols)

        # Create a DataFrame to indicate whether the measurement is present for each patient
        measurements_indicator = pd.DataFrame(0, index=data_X.index, columns=physiology_cols)

        # for patient_id in data_X.index.unique():
        patient_ids = list(data_X.index.unique())
        for idx in tqdm(range(len(patient_ids))):
            patient_id = patient_ids[idx]
            for physiology_col in physiology_cols:
                # filter_columns = [col for col in data_X.columns if physiology_col in col]
                # print(self.dataset_types)
                if self.dataset_types[physiology_col] == 'Medical':
                    filter_columns = self.dataset_columns['Medical']
                elif self.dataset_types[physiology_col] == 'Panel':
                    filter_columns = self.dataset_columns['Panel']

                # print(filter_columns)
                # print(self.dataset_columns['static'])
                # filter_columns += self.dataset_columns['static']
                filter_columns += self.dataset_columns['Demographic']
                for stats_column in self.dataset_columns['stats']:
                    for column in data_X.columns:
                        if column.split('_')[0] == stats_column:
                            filter_columns += [column]

                removal_columns = []
                for column in filter_columns:
                    if column == 'NUMBER' or column == 'chunk_idx' or column == 'chunk_size':
                        removal_columns.append(column)

                for column in removal_columns:
                    filter_columns.remove(column)

                for i, column in enumerate(filter_columns):
                    if isinstance(column, str):
                        if '<' in column:
                            # print(column.replace('<', 'lessthan'))
                            column = column.replace('<', 'lessthan')
                            filter_columns[i] = column
                        if '>' in column:
                            column = column.replace('>', 'greaterthan')
                            filter_columns[i] = column
                        if '=' in column:
                            column = column.replace('=', 'equalto')
                            filter_columns[i] = column


                X = data_X.loc[patient_id, filter_columns]
                X = X.to_frame().T

                #This should only happen for pattern data!

                # print(physiology_col, data_X[physiology_col + '_chunk'].unique())
                if X[physiology_col + '_chunk'].values[0] == np.max(data_X[physiology_col + '_chunk'].unique()):
                    X = X.drop(physiology_col + '_chunk', axis=1)
                    measurement_taken = 1
                    # print(physiology_col)
                    # print(self.models[physiology_col])
                    # print(self.models[physiology_col].feature_names)
                    proba = self.models[physiology_col].predict_proba(X)

                else:
                    proba = np.zeros((1, 2))
                    # proba[0, 0] = np.nan
                    # proba[0, 1] = np.nan
                    proba[0, 0] = 0.5
                    proba[0, 1] = 0.5
                    measurement_taken = 0

                predictions.loc[patient_id, physiology_col] = proba[0, 1]
                measurements_indicator.loc[patient_id, physiology_col] = measurement_taken

        return predictions, measurements_indicator

    def predict_proba(self, data_X, n_cv):

        preds_final = np.zeros((data_X.shape[0], 2))
        # print('data_X:', data_X.shape)
        preds_matrix = pd.DataFrame(np.zeros((data_X.shape[0], len(self.physiology_columns))),
                                    columns=self.physiology_columns,
                                    index=data_X.index).sort_index()
        measurement_matrix = self.measurement_matrix[self.measurement_matrix.index.isin(data_X.index)].sort_index()
        data_X = data_X.sort_index()

        for physiology_column in self.physiology_columns:
            columns_filt = self.filter_columns(data=data_X,
                                               physiology_column=physiology_column)

            preds = self.models[physiology_column][n_cv].predict_proba(data_X.loc[:, columns_filt])[:, 1]

            preds_matrix.loc[:, physiology_column] = preds
            preds_matrix.loc[measurement_matrix[measurement_matrix[physiology_column]==0].index ,physiology_column] = 0.5

        preds_final_temp = preds_matrix.mean(axis=1)

        preds_final[:, 1] = preds_final_temp.values
        preds_final[:, 0] = 1 - preds_final_temp.values

        # print('preds:', preds_final.shape)
        return preds_final
    def predict(self, data_X, n_cv):

        proba = self.predict_proba(data_X=data_X, n_cv=n_cv)

        preds = np.zeros((proba.shape[0], 1))

        preds[proba[:, 1] >= 0.5] = 1

        return preds


class HierarchicalModelSimple(HierarchicalModelBase):

    def __init__(self,
                 model_types,
                 physiology_columns,
                 n_experiments=10,
                 n_cv=5,
                 seed=10):
        self.physiology_columns = physiology_columns
        self.measurement_matrix = None
        self.n_experiments = n_experiments
        self.seed = seed
        self.n_cv = n_cv
        self.clfs = {}
        self.model_types = model_types
        self.model_hyperparameters_optimisation = {}
        self.model_hyperparameters_final = {}
        self.models = {}
        self.top_model_AUCs = {}
        self.model_type = 'heirarchical'

        self.initialise_optimisation_space()

class HierarchicalModelXGBoost:

    def __init__(self, model):
        self.model = model

    def fit(self, data_sets_train, targets_train, models, data_sets_validation=None, targets_validation=None):

        feature_matrix_train = self.calculate_feature_matrix(data_sets_train, models)
        feature_matrix_validation = self.calculate_feature_matrix(data_sets_validation, models)

        eval_set = [(feature_matrix_validation, targets_validation.values)]

        self.model.fit(feature_matrix_train, targets_train, eval_set=eval_set, verbose=False)

    def calculate_feature_matrix(self, data_X):

        feature_matrices = self.calculate_feature_matrices(data_X)

        feature_matrix = pd.concat(feature_matrices, axis=1)

        return feature_matrix

    def calculate_feature_matrices(self, data_X):

        # Create a list of the available physiology columns
        physiology_cols = list(models.keys())

        # Create a DataFrame to store all the predictions from the first stage
        predictions_cols = []
        for i, column in enumerate(physiology_cols):
            predictions_cols.append(column + '_prob')

        predictions = pd.DataFrame(0, index=data_sets['main'].index, columns=predictions_cols)

        # Create a DataFrame to indicate whether the measurement is present for each patient
        measurement_cols = []
        for i, column in enumerate(physiology_cols):
            measurement_cols.append(column + '_active')

        measurements_indicator = pd.DataFrame(0, index=data_sets['main'].index, columns=measurement_cols)

        for patient_id in data_sets['main'].index.unique():
            for physiology_col in physiology_cols:
                current_columns = []

                for column in data_sets['main'].columns:
                    if physiology_col == column.split('_')[0]:
                        current_columns.append(column)

                # patient_idx = data_sets['main'][data_sets['main'].index == patient_id].index

                X = data_sets['main'].loc[patient_id, current_columns]
                X = X.to_frame().T
                X = X.merge(right=data_sets['demographic'], how='left', left_index=True, right_index=True)

                columns = list(X.columns)
                columns_corrected = []

                for column in columns:
                    column = column.replace('<', 'lessthan')
                    column = column.replace('>', 'greaterthan')
                    column = column.replace('=', 'equalto')
                    columns_corrected.append(column)

                X.columns = columns_corrected

                if X[physiology_col + '_chunk'].values[0] == 1:
                    X = X.drop(physiology_col + '_chunk', axis=1)
                    measurement_taken = 1
                    proba = models[physiology_col].predict_proba(X)

                else:
                    proba = np.zeros((1, 2))
                    proba[0, 0] = 0.5
                    proba[0, 1] = 0.5
                    measurement_taken = 0

                predictions.loc[patient_id, physiology_col + '_prob'] = proba[0, 1]
                measurements_indicator.loc[patient_id, physiology_col + '_active'] = measurement_taken

        return predictions, measurements_indicator
