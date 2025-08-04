import numpy as np
import pandas as pd
import random
from LSTMBasedFunctions import *
from HierarchicalModels import *
import xgboost as xgb
from sklearn.neighbors import KNeighborsClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm
import copy
from skorch import NeuralNetBinaryClassifier
from FullyConnectedNN import ClassificationModule

from torch.utils.data import DataLoader
from LSTMModel import *

from clustering import *


class NestedCV:

    def __init__(self, seed):
        self.seed = seed

    def create_stratified_cvs(self,
                              data,
                              target_column,
                              n_cv,
                              shuffle=True):

        if shuffle:
            data = data.sample(frac=1, random_state=self.seed)

        data_all = copy.deepcopy(data)

        data = data[data['chunk_idx']==0]
        splits = {}

        for cv in range(n_cv):
            class_1_data = data[data[target_column] == 0]
            class_2_data = data[data[target_column] == 1]

            n_val_class_1 = int(np.round(class_1_data.shape[0] / n_cv))
            n_val_class_2 = int(np.round(class_2_data.shape[0] / n_cv))

            class_1_index = list(class_1_data.index)
            class_2_index = list(class_2_data.index)

            # First define the stratified validation split
            split_2 = class_1_index[cv * n_val_class_1:(cv + 1) * n_val_class_1] + class_2_index[cv * n_val_class_2:(cv + 1) * n_val_class_2]
            # The training split is then nothing in the validation split
            split_1 = list(set(class_1_index + class_2_index) - set(split_2))

            splits[cv] = [split_1, split_2]

        return splits

    def create_cvs(self,
                   data,
                   n_cv,
                   shuffle=True):

        if shuffle:
            data = data.sample(frac=1, random_state=self.seed)

        splits = {}

        for cv in range(n_cv):
            n_val = int(np.round(data.shape[0] / n_cv))
            data_index = list(data.index)

            # First define the stratified validation split
            split_2 = data_index[cv * n_val:(cv + 1) * n_val]
            # The training split is then nothing in the validation split
            split_1 = list(set(data_index) - set(split_2))
            splits[cv] = [split_1, split_2]

        return splits

    def log_experiment_information(self,
                                   chunk_size,
                                   data_type,
                                   experiment_log_path,
                                   experiment_name,
                                   hyperparameter_search_type,
                                   model_type,
                                   n_cv_inner,
                                   n_cv_outer,
                                   n_experiments,
                                   patient_removed,
                                   result_metric,
                                   result_validation,
                                   result_test_inner,
                                   result_test_outer,
                                   seed,
                                   stratification_type,
                                   target_column):

        columns = ['experiment_name',
                   'chunk_size',
                   'data_type',
                   'hyperparameter_search_type',
                   'model_type',
                   'n_cv_inner',
                   'n_cv_outer',
                   'n_experiments',
                   'patient_removed',
                   'result_metric',
                   'result_validation',
                   'result_test_inner',
                   'result_test_outer',
                   'seed',
                   'stratification_type',
                   'target_column']

        data = [experiment_name,
                chunk_size,
                data_type,
                hyperparameter_search_type,
                model_type,
                n_cv_inner,
                n_cv_outer,
                n_experiments,
                patient_removed,
                result_metric,
                result_validation,
                result_test_inner,
                result_test_outer,
                seed,
                stratification_type,
                target_column]

        data = pd.DataFrame([data], columns=columns)
        data.to_csv(path.join(experiment_log_path, 'experiment_log.csv'), mode='a', index=False)

    def run(self):
        pass

class NestedCVPanel(NestedCV):

    def __init__(self, seed):
        self.seed = seed

    def run(self,
            data_X,
            data_Y,
            experiments,
            n_cv_outer,
            n_cv_inner,
            target_column,
            imputation,
            model_type,
            los_target,
            dataset_type,
            chunk_size,
            total_data,
            stratification,
            debugging=False,
            drop_patients=[],
            internal_test=False,
            external_test=True):

        # for patient_id in drop_patients:

        data_X = data_X.drop(drop_patients, axis=0, errors='ignore')
        data_Y = data_Y.drop(drop_patients, axis=0, errors='ignore')

        data_X = data_X.sort_index(ascending=True)
        data_Y = data_Y.sort_index(ascending=True)

        data_X_orig = copy.deepcopy(data_X)
        data_Y_orig = copy.deepcopy(data_Y)

        if stratification == 'balanced':
            outer_splits = self.create_stratified_cvs(data=data_Y,
                                                      target_column=target_column,
                                                      n_cv=n_cv_outer,
                                                      shuffle=True)
        elif stratification == 'random':
            outer_splits = self.create_cvs(data=data_Y,
                                           n_cv=n_cv_outer,
                                           shuffle=True)

        # Create a results object to track the test performance based on the OUTER loop cv models
        ResultsTest = Results(model_type=model_type,
                              parameters={},
                              n_cv=n_cv_outer,
                              los_target=los_target,
                              dataset_type=dataset_type,
                              chunk_size=chunk_size,
                              total_data=total_data)

        # Create a results object to track the test performance based on the INNER loop cv models
        ResultsTestInnerCVModels = Results(model_type=model_type,
                                           parameters={},
                                           n_cv=n_cv_outer,
                                           los_target=los_target,
                                           dataset_type=dataset_type,
                                           chunk_size=chunk_size,
                                           total_data=total_data)

        dataset_name = f'Finalmodelling_earlystopping_{imputation}_stratified_{True}_reduction_nestedCV_imputed_{imputation}'

        experiment_name = f'{model_type}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}'
        summary_results_path = path.join(
            '',
            dataset_name, dataset_type, f'prediction_amount_{chunk_size}', target_column, experiment_name)
        experiment_log_path = path.join(
            '',
            dataset_name, dataset_type, f'prediction_amount_{chunk_size}', target_column)

        # First conduct the outer loop
        for cv_outer_split in tqdm(range(n_cv_outer), desc='Outer loop progress', leave=False, colour='green',
                                   ncols=80):

            data_X_outer_trainval = data_X[data_X.index.isin(outer_splits[cv_outer_split][0])].copy()
            data_Y_outer_trainval = data_Y[data_Y.index.isin(outer_splits[cv_outer_split][0])].copy()
            patient_ids_trainval = list(data_Y_outer_trainval.index)

            data_X_outer_test = data_X[data_X.index.isin(outer_splits[cv_outer_split][1])].copy()
            data_Y_outer_test = data_Y[data_Y.index.isin(outer_splits[cv_outer_split][1])].copy()
            patient_ids_test = list(data_Y_outer_test.index)

            # Create a variable to monitor the best AUC
            AUC_best = 0

            # Keep track of the best model parameters
            model_params_best = {}
            params_best = {}
            experiment_best = 0

            # Create a results object to track the test performance based on the individual OUTER loop cv models, i.e. the
            # average performance of these results should be the same as the result in ResultsTest
            ResultsTestOCV = Results(model_type=model_type,
                                     parameters={},
                                     n_cv=1,
                                     los_target=los_target,
                                     dataset_type=dataset_type,
                                     chunk_size=chunk_size,
                                     total_data=total_data)

            # No for each hyperparameter experiment run the inner loop and collect the results
            for experiment in tqdm(range(experiments.n_experiments), desc='Inner loop progress', leave=False,
                                   colour='green', ncols=80):

                save_folders_created = False
                # These parameters are used for logging purposes
                parameters = experiments.generate_parameters(n=experiment)
                parameters['n_epochs_stop'] = [[]]
                parameters['seed'] = [self.seed]
                parameters["imputed"] = [imputation]
                parameters["OuterCV IDX"] = [cv_outer_split]

                # These parameters are used to control the sklearn model
                parameters_model = experiments.generate_parameters_sklearn(n=experiment)
                parameters_model_orig = deepcopy(parameters_model)

                clfs = []

                # Create the results object to track the results of each experiment
                ResultsTrain = Results(model_type=model_type,
                                       parameters=parameters,
                                       n_cv=n_cv_inner,
                                       los_target=los_target,
                                       dataset_type=dataset_type,
                                       chunk_size=chunk_size,
                                       total_data=total_data)

                ResultsValidation = Results(model_type=model_type,
                                            parameters=parameters,
                                            n_cv=n_cv_inner,
                                            los_target=los_target,
                                            dataset_type=dataset_type,
                                            chunk_size=chunk_size,
                                            total_data=total_data)

                ResultsTestCV = Results(model_type=model_type,
                                        parameters=parameters,
                                        n_cv=n_cv_inner,
                                        los_target=los_target,
                                        dataset_type=dataset_type,
                                        chunk_size=chunk_size,
                                        total_data=total_data)

                # print(ResultsValidation.results_best)

                ### Split the CV data into independent train and validation splits
                patient_ids_trainval_cv = deepcopy(patient_ids_trainval)
                if stratification == 'balanced':
                    inner_splits = self.create_stratified_cvs(data=data_Y[data_Y.index.isin(patient_ids_trainval_cv)],
                                                              target_column=target_column,
                                                              n_cv=n_cv_inner,
                                                              shuffle=True)
                elif stratification == 'random':
                    inner_splits = self.create_cvs(data=data_Y[data_Y.index.isin(patient_ids_trainval_cv)],
                                                   n_cv=n_cv_inner,
                                                   shuffle=True)

                # Run the inner loop
                for n in range(n_cv_inner):

                    ### Create the save folders for models and results if this hasn't been done already ###
                    if save_folders_created == False:
                        dataset_name = dataset_name.split('.')[0]
                        results_path = create_results_folder_classification_static(dataset_name=dataset_name,
                                                                                   target=target_column,
                                                                                   chunk_size=chunk_size,
                                                                                   dataset_type=dataset_type,
                                                                                   model_type=experiment_name,
                                                                                   physiology_columns=None)

                        results_path_orig = results_path

                        model_path = create_model_folder_classification_static(dataset_name=dataset_name,
                                                                               target=target_column,
                                                                               chunk_size=chunk_size,
                                                                               dataset_type=dataset_type,
                                                                               model_type=experiment_name,
                                                                               physiology_columns=None)

                        model_path_orig = model_path

                        save_folders_created = True

                    parameters_model = deepcopy(parameters_model_orig)

                    patient_ids_train = inner_splits[n][0]
                    patient_ids_val = inner_splits[n][1]

                    ### Filter the data sets using the relevent patient_ids ###
                    data_X_train = data_X_outer_trainval[data_X_outer_trainval.index.isin(patient_ids_train)]
                    data_X_val = data_X_outer_trainval[data_X_outer_trainval.index.isin(patient_ids_val)]

                    data_Y_train = data_Y_outer_trainval[data_Y_outer_trainval.index.isin(patient_ids_train)]
                    data_Y_val = data_Y_outer_trainval[data_Y_outer_trainval.index.isin(patient_ids_val)]

                    ### Convert the datasets ready for modelling ###
                    X_train, y_train = convert2static_input(data_X=data_X_train,
                                                            data_y=data_Y_train,
                                                            targets_column=target_column,
                                                            fillna=True,
                                                            drop_index=False)

                    X_validation, y_validation = convert2static_input(data_X=data_X_val,
                                                                      data_y=data_Y_val,
                                                                      targets_column=target_column,
                                                                      fillna=True,
                                                                      drop_index=False)

                    if debugging:
                        check_dataset_integrity(data_set_1=X_train, data_set_2=y_train, dataset_type='training_cv')
                        check_dataset_integrity(data_set_1=X_validation, data_set_2=y_validation,
                                                dataset_type='validation_cv')

                        check_dataset_independence(data_set_1=X_train, data_set_2=X_validation)
                        check_dataset_independence(data_set_1=y_train, data_set_2=y_validation)

                        check, correct, errors = check_data_integrity(data_ground_truth=data_X_orig, data_check=X_train,
                                                                      n_checks=1000)
                        if not check:
                            print(f'Training X data, {check}, {correct}, {errors}')

                        check, correct, errors = check_data_integrity(data_ground_truth=data_Y_orig, data_check=y_train,
                                                                      n_checks=1000)

                        if not check:
                            print(f'Training Y data, {check}, {correct}, {errors}')

                        check, correct, errors = check_data_integrity(data_ground_truth=data_X_orig,
                                                                      data_check=X_validation,
                                                                      n_checks=1000)
                        if not check:
                            print(f'Validation X data, {check}, {correct}, {errors}')

                        check, correct, errors = check_data_integrity(data_ground_truth=data_Y_orig,
                                                                      data_check=y_validation,
                                                                      n_checks=1000)
                        if not check:
                            print(f'Validation Y data, {check}, {correct}, {errors}')

                    if internal_test:
                        data_X_internal_test = data_X[data_X.index.isin(patient_ids_test)].copy()
                        data_Y_internal_test = data_Y[data_Y.index.isin(patient_ids_test)].copy()

                        X_internal_test, y_internal_test = convert2static_input(data_X=data_X_internal_test,
                                                                                data_y=data_Y_internal_test,
                                                                                targets_column=target_column,
                                                                                fillna=True,
                                                                                drop_index=False)

                    X_train = X_train.replace([np.inf, -np.inf], np.nan)
                    X_validation = X_validation.replace([np.inf, -np.inf], np.nan)

                    X_train_cols = X_train.columns
                    X_validation_cols = X_validation.columns

                    X_train_idx = X_train.index
                    X_validation_idx = X_validation.index

                    ### Apply feature scalling and fill any missing values with the training mean
                    scaler = StandardScaler()
                    X_train = X_train.fillna(0)
                    X_validation = X_validation.fillna(0)
                    X_train = X_train.fillna(np.nanmean(X_train))
                    X_validation = X_validation.fillna(np.nanmean(X_validation))

                    X_train = scaler.fit_transform(X_train)
                    X_validation = scaler.transform(X_validation)

                    X_train = pd.DataFrame(X_train, columns=X_train_cols, index=X_train_idx)
                    X_validation = pd.DataFrame(X_validation, columns=X_validation_cols, index=X_validation_idx)

                    ### Create the scale position_weight used for class balancing in training ###
                    scale_pos_weight = y_train[y_train == 0].shape[0] / y_train[y_train == 1].shape[0]

                    X_train = X_train.sort_index(ascending=True)
                    y_train = y_train.sort_index(ascending=True)

                    X_validation = X_validation.sort_index(ascending=True)
                    y_validation = y_validation.sort_index(ascending=True)

                    if internal_test:
                        X_internal_test = X_internal_test.replace([np.inf, -np.inf], np.nan)

                        X_internal_test_cols = X_internal_test.columns
                        X_internal_test_idx = X_internal_test.index
                        ### Apply feature scalling and fill any missing values with the training mean
                        X_internal_test = X_internal_test.fillna(np.nanmean(X_train))
                        X_internal_test = X_internal_test.fillna(0)
                        X_internal_test = scaler.transform(X_internal_test)
                        X_internal_test = pd.DataFrame(X_internal_test, columns=X_internal_test_cols,
                                                       index=X_internal_test_idx)
                        X_internal_test = X_internal_test.sort_index(ascending=True)
                        y_internal_test = y_internal_test.sort_index(ascending=True)

                    if debugging:
                        check_dataset_integrity(data_set_1=X_train, data_set_2=y_train, dataset_type='training_cv')
                        check_dataset_integrity(data_set_1=X_validation, data_set_2=y_validation,
                                                dataset_type='validation_cv')
                        check_dataset_integrity(data_set_1=X_internal_test, data_set_2=y_internal_test,
                                                dataset_type='test_cv')

                    # print(model_type)
                    ### Create the classifier ###
                    if model_type == 'XGBoost':
                        ### Specify the extra XGBoost model parameters needed for training ###
                        parameters_model['scale_pos_weight'] = scale_pos_weight
                        parameters_model['tree_method'] = 'gpu_hist'
                        parameters_model['eval_metric'] = 'auc'
                        parameters_model['max_bin'] = 256
                        parameters_model['gpu_id'] = 0
                        parameters_model['random_state'] = self.seed
                        parameters_model['verbosity'] = 0
                        parameters_model['n_estimators'] = experiments.experiments['n_estimators'][experiment]
                        clf = xgb.XGBClassifier(**parameters_model)
                    elif model_type == 'XGBoost_earlystopping':
                        ### Specify the extra XGBoost model parameters needed for training ###
                        parameters_model['scale_pos_weight'] = scale_pos_weight
                        parameters_model['tree_method'] = 'gpu_hist'
                        parameters_model['eval_metric'] = 'auc'
                        parameters_model['max_bin'] = 256
                        parameters_model['gpu_id'] = 0
                        parameters_model['random_state'] = self.seed
                        parameters_model['verbosity'] = 0
                        parameters_model['n_estimators'] = experiments.experiments['n_estimators'][experiment]
                        parameters_model['early_stopping_rounds'] = 10
                        clf = xgb.XGBClassifier(**parameters_model)
                    elif model_type == 'logistic_regression':
                        clf = LogisticRegression(**parameters_model)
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
                        clf = KNeighborsClassifier(**parameters_model)
                    elif model_type == 'naive_bayes':
                        clf = GaussianNB(**parameters_model)
                    elif model_type == 'fcnn':
                        device = 'cuda' if torch.cuda.is_available() else 'cpu'
                        parameters_model['input_dim'] = X_train.shape[1]
                        lr = parameters['lr'][0]
                        max_epochs = parameters['max_epochs'][0]

                        del parameters_model['lr']
                        del parameters_model['max_epochs']

                        ClassificationModuleObj = ClassificationModule(**parameters_model)
                        callbacks = []

                        clf = NeuralNetBinaryClassifier(
                            ClassificationModuleObj,
                            criterion=torch.nn.BCEWithLogitsLoss,
                            optimizer=torch.optim.Adam,
                            max_epochs=max_epochs,
                            lr=lr,
                            device=device,
                            callbacks=callbacks,
                            verbose=0
                        )

                    ### Train the model with/without early stopping ###
                    if model_type == 'XGBoost_earlystopping':
                        eval_set = [(X_validation, y_validation)]
                        clf.fit(X_train, y_train, eval_set=eval_set, verbose=False)
                        parameters['n_epochs_stop'][0].append(clf.best_iteration)
                        # parameters_model['early_stopping_rounds'] = 25
                        parameters_model['n_estimators'] = clf.best_iteration
                        del parameters_model['early_stopping_rounds']
                        clf = xgb.XGBClassifier(**parameters_model)
                        clf.fit(X_train, y_train, verbose=True)
                    elif model_type == 'XGBoost':
                        clf.fit(X_train.reset_index(drop=True), y_train.reset_index(drop=True))
                    elif model_type == 'fcnn':
                        clf.fit(X=X_train.astype(np.float32).values,
                                y=y_train.values.ravel().astype(np.float32))
                    else:
                        clf.fit(X=X_train.reset_index(drop=True), y=y_train.values.ravel())

                    #### Save the predictions
                    if model_type == 'fcnn':
                        y_score_train = clf.predict_proba(X=X_train.astype(np.float32).values)
                        y_pred_train = clf.predict(X=X_train.astype(np.float32).values)
                    else:
                        y_score_train = clf.predict_proba(X_train)
                        y_pred_train = clf.predict(X_train)

                    y_pred_train = pd.DataFrame(np.hstack((y_pred_train.reshape((-1, 1)), y_score_train[:, 1].reshape((-1, 1)))), columns=['class', 'class_prob'],
                                                index=y_train.index)

                    if model_type == 'fcnn':
                        y_score_validation = clf.predict_proba(X_validation.astype(np.float32).values)
                        y_pred_validation = clf.predict(X_validation.astype(np.float32).values)
                    else:
                        y_score_validation = clf.predict_proba(X_validation)
                        y_pred_validation = clf.predict(X_validation)
                    y_pred_val = pd.DataFrame(
                        np.hstack((y_pred_validation.reshape((-1, 1)), y_score_validation[:, 1].reshape((-1, 1)))),
                        columns=['class', 'class_prob'],
                        index=y_validation.index)

                    if model_type == 'fcnn':
                        y_score_test = clf.predict_proba(X_internal_test.astype(np.float32).values)
                        y_pred_test = clf.predict(X_internal_test.astype(np.float32).values)
                    else:
                        y_score_test = clf.predict_proba(X_internal_test)
                        y_pred_test = clf.predict(X_internal_test)

                    y_pred_test = pd.DataFrame(
                        np.hstack((y_pred_test.reshape((-1, 1)), y_score_test[:, 1].reshape((-1, 1)))),
                        columns=['class', 'class_prob'],
                        index=y_internal_test.index)

                    y_pred_train.to_csv(path.join(results_path, f'preds_train_{cv_outer_split}_{n}_{self.seed}.csv'))
                    y_pred_val.to_csv(path.join(results_path, f'preds_val_{cv_outer_split}_{n}_{self.seed}.csv'))
                    y_pred_test.to_csv(path.join(results_path, f'preds_test_{cv_outer_split}_{n}_{self.seed}.csv'))

                    ### save the feature importance
                    if model_type == 'XGBoost' or model_type == 'XGBoost_earlystopping':
                        feature_important = clf.get_booster().get_score(importance_type='weight')
                        keys = list(feature_important.keys())
                        values = list(feature_important.values())
                        feature_importance = pd.DataFrame(data=values, index=keys, columns=["score"])

                        feature_importance['score abs'] = feature_importance['score'].abs()
                        feature_importance = feature_importance.sort_values(by="score abs", ascending=False)

                        feature_importance.to_csv(path.join(results_path,
                                                            f'feature_importance_internal_{cv_outer_split}_{n}_{self.seed}.csv'))
                    elif model_type == 'logistic_regression':
                        keys = clf.feature_names_in_
                        values = clf.coef_.T
                        feature_importance = pd.DataFrame(data=values, index=keys, columns=["score"])

                        feature_importance['score abs'] = feature_importance['score'].abs()
                        feature_importance = feature_importance.sort_values(by="score abs", ascending=False)

                        feature_importance.to_csv(path.join(results_path,
                                                            f'feature_importance_internal_{cv_outer_split}_{n}_{self.seed}.csv'))



                    ### Add the classifier to the list of classifiers used in CV ###
                    clfs.append(clf)

                    if model_type == 'fcnn':
                        ResultsTrain.evaluate_model_static(clf=clf,
                                                           data_X=X_train.reset_index(drop=True).astype(np.float32).values,
                                                           data_y=y_train.reset_index(drop=True).astype(np.float32).values)

                        ResultsValidation.evaluate_model_static(clf=clf,
                                                                data_X=X_validation.reset_index(drop=True).astype(np.float32).values,
                                                                data_y=y_validation.reset_index(drop=True).astype(np.float32).values)

                        if internal_test:
                            ResultsTestCV.evaluate_model_static(clf=clf,
                                                                data_X=X_internal_test.reset_index(drop=True).astype(np.float32).values,
                                                                data_y=y_internal_test.reset_index(drop=True).astype(np.float32).values)
                    else:
                        ResultsTrain.evaluate_model_static(clf=clf,
                                                           data_X=X_train.reset_index(drop=True),
                                                           data_y=y_train.reset_index(drop=True))

                        ResultsValidation.evaluate_model_static(clf=clf,
                                                                data_X=X_validation.reset_index(drop=True),
                                                                data_y=y_validation.reset_index(drop=True))

                        if internal_test:
                            ResultsTestCV.evaluate_model_static(clf=clf,
                                                                data_X=X_internal_test.reset_index(drop=True),
                                                                data_y=y_internal_test.reset_index(drop=True))

                ### Process all of the results after CV is completed ###
                ResultsTrain.set_foldername(folder_path=results_path)
                ResultsValidation.set_foldername(folder_path=results_path)

                ResultsTrain.update_parameters(parameters=parameters)
                ResultsValidation.update_parameters(parameters=parameters)

                ResultsTrain.aggregate_results()
                ResultsValidation.aggregate_results()
                ResultsTestCV.aggregate_results()

                update_best = ResultsValidation.check_update_best(maximise='auroc')
                # print(ResultsValidation.results_best)

                ResultsTrain.update_best(results_path, n_cv=n_cv_inner, maximise='auroc', data_type='train',
                                         update=True)
                ResultsValidation.update_best(results_path, n_cv=n_cv_inner, maximise='auroc', data_type='validationCV',
                                              update=True)
                ResultsTestCV.update_best(results_path, n_cv=n_cv_inner, maximise='auroc', data_type='test',
                                          update=True)

                # print(f'ResultsTrain: {len(ResultsTrain.results["auroc"])}')
                # print(f'ResultsValidation: {len(ResultsValidation.results["auroc"])}')

                ResultsTrain.save_results(path_save=summary_results_path,
                                          filename=f'results_train_xgboost_{self.seed}.csv')
                ResultsValidation.save_results(path_save=summary_results_path,
                                               filename=f'results_validationcv_{model_type}_{self.seed}.csv')

                if internal_test:
                    ResultsTestCV.set_foldername(folder_path=results_path)
                    ResultsTestCV.update_parameters(parameters=parameters)
                    ResultsTestCV.aggregate_results()
                    # print(f'ResultsTestCV: {len(ResultsTestCV.results["auroc"])}')
                    ResultsTestCV.update_best(results_path, n_cv=n_cv_inner, maximise='auroc', data_type='testcv',
                                              update=True)

                    ResultsTestCV.save_results(path_save=summary_results_path,
                                               filename=f'results_test_innercv_{model_type}_{self.seed}.csv')

                if ResultsValidation.results_best['auroc']['mean'] > AUC_best:
                    AUC_best = ResultsValidation.results_best['auroc']['mean']
                    model_params_best[cv_outer_split] = parameters_model
                    params_best[cv_outer_split] = parameters
                    clfs_best = deepcopy(clfs)

            if internal_test:
                for clf in clfs_best:
                    if model_type == 'fcnn':
                        ResultsTestInnerCVModels.evaluate_model_static(clf=clf,
                                                                       data_X=X_internal_test.reset_index(drop=True).astype(np.float32).values,
                                                                       data_y=y_internal_test.reset_index(drop=True).astype(np.float32).values)
                    else:
                        ResultsTestInnerCVModels.evaluate_model_static(clf=clf,
                                                                       data_X=X_internal_test.reset_index(
                                                                           drop=True),
                                                                       data_y=y_internal_test.reset_index(
                                                                           drop=True))

            if external_test:
                # Now retrain on all the data and test on the outer loop held out test  with the best model
                early_stopping = False
                data_X_train = data_X_outer_trainval.copy()
                data_Y_train = data_Y_outer_trainval.copy()

                data_X_outer_test = data_X_outer_test.copy()
                data_Y_outer_test = data_Y_outer_test.copy()

                ### Process the datasets ###
                X_train, y_train = convert2static_input(data_X=data_X_train,
                                                        data_y=data_Y_train,
                                                        targets_column=target_column,
                                                        fillna=True,
                                                        drop_index=False)

                X_external_test, y_external_test = convert2static_input(data_X=data_X_outer_test,
                                                                        data_y=data_Y_outer_test,
                                                                        targets_column=target_column,
                                                                        fillna=True,
                                                                        drop_index=False)

                if debugging:
                    check, correct, errors = check_data_integrity(data_ground_truth=data_X_orig, data_check=X_train,
                                                                  n_checks=1000)
                    if not check:
                        print(f'Training X data, {check}, {correct}, {errors}')

                    check, correct, errors = check_data_integrity(data_ground_truth=data_Y_orig, data_check=y_train,
                                                                  n_checks=1000)

                    if not check:
                        print(f'Training Y data, {check}, {correct}, {errors}')

                    check, correct, errors = check_data_integrity(data_ground_truth=data_X_orig,
                                                                  data_check=X_external_test,
                                                                  n_checks=1000)
                    if not check:
                        print(f'Test X data, {check}, {correct}, {errors}')

                    check, correct, errors = check_data_integrity(data_ground_truth=data_Y_orig,
                                                                  data_check=y_external_test,
                                                                  n_checks=1000)
                    if not check:
                        print(f'Test Y data, {check}, {correct}, {errors}')

                    check_dataset_integrity(data_set_1=X_train, data_set_2=y_train, dataset_type='training_cv')
                    check_dataset_integrity(data_set_1=X_external_test, data_set_2=y_external_test,
                                            dataset_type='test_cv')

                    check_dataset_independence(data_set_1=X_train, data_set_2=X_external_test)
                    check_dataset_independence(data_set_1=y_train, data_set_2=y_external_test)

                X_train = X_train.replace([np.inf, -np.inf], np.nan)
                X_external_test = X_external_test.replace([np.inf, -np.inf], np.nan)
                if model_type != 'XGBoost' or model_type != 'XGBoost_earlystopping':
                    ### Scale and fill any missing data using the training data ###
                    scaler = StandardScaler()

                    X_train = X_train.fillna(np.nanmean(X_train))
                    X_external_test = X_external_test.fillna(np.nanmean(X_external_test))

                    X_train = X_train.fillna(0)
                    X_external_test = X_external_test.fillna(0)

                    X_train_cols = X_train.columns
                    X_external_test_cols = X_external_test.columns

                    X_train_idx = X_train.index
                    X_external_test_idx = X_external_test.index

                    X_train = scaler.fit_transform(X_train)
                    X_external_test = scaler.transform(X_external_test)

                    X_train = pd.DataFrame(X_train, columns=X_train_cols, index=X_train_idx)
                    X_external_test = pd.DataFrame(X_external_test, columns=X_external_test_cols,
                                                   index=X_external_test_idx)

                parameters_model = model_params_best[cv_outer_split]
                parameters = params_best[cv_outer_split]
                ResultsTest.update_parameters_outerfolds(parameters=parameters_model, cv=cv_outer_split)

                ### Define class balance and evaluation set ###
                scale_pos_weight = y_train[y_train == 0].shape[0] / y_train[y_train == 1].shape[0]


                X_train = X_train.sort_index(ascending=True)
                y_train = y_train.sort_index(ascending=True)

                X_external_test = X_external_test.sort_index(ascending=True)
                y_external_test = y_external_test.sort_index(ascending=True)

                if debugging:
                    check_dataset_integrity(data_set_1=X_train, data_set_2=y_train, dataset_type='train_cv')
                    check_dataset_integrity(data_set_1=X_external_test, data_set_2=y_external_test,
                                            dataset_type='test_cv')

                # ### Create and train the classifier ###
                # clf = xgb.XGBClassifier(**parameters_model)
                #
                # clf.fit(X_train, y_train, verbose=True)

                ### Create the classifier ###
                if model_type == 'XGBoost':
                    ### Specify the extra XGBoost model parameters needed for training ###

                    parameters_model['scale_pos_weight'] = scale_pos_weight
                    clf = xgb.XGBClassifier(**parameters_model)
                elif model_type == 'XGBoost_earlystopping':
                    ### Specify the extra XGBoost model parameters needed for training ###

                    parameters_model['scale_pos_weight'] = scale_pos_weight
                    clf = xgb.XGBClassifier(**parameters_model)
                elif model_type == 'logistic_regression':
                    clf = LogisticRegression(**parameters_model)
                elif model_type == 'gaussian_process':
                    clf = GaussianProcessClassifier(**parameters_model)
                elif model_type == 'svm':
                    clf_svm = SVC(**parameters_model)
                    clf = CalibratedClassifierCV(clf_svm)
                elif model_type == 'knn':
                    clf = KNeighborsClassifier(**parameters_model)
                elif model_type == 'naive_bayes':
                    clf = GaussianNB(**parameters_model)
                elif model_type == 'fcnn':
                    device = 'cuda' if torch.cuda.is_available() else 'cpu'
                    parameters_model['input_dim'] = X_train.shape[1]
                    lr = parameters['lr'][0]
                    max_epochs = parameters['max_epochs'][0]

                    # del parameters_model['lr']
                    # del parameters_model['max_epochs']
                    ClassificationModuleObj = ClassificationModule(**parameters_model)
                    callbacks = []

                    clf = NeuralNetBinaryClassifier(
                        ClassificationModuleObj,
                        criterion=torch.nn.BCEWithLogitsLoss,
                        optimizer=torch.optim.Adam,
                        max_epochs=max_epochs,
                        lr=lr,
                        device=device,
                        callbacks=callbacks,
                        verbose=0
                    )

                ### Train the model with/without early stopping ###
                if model_type == 'XGBoost_earlystopping':
                    eval_set = [(X_validation, y_validation)]
                    clf.fit(X_train, y_train, eval_set=eval_set, verbose=False)
                    parameters['n_epochs_stop'][0].append(clf.best_iteration)
                    # parameters_model['early_stopping_rounds'] = 25
                    parameters_model['n_estimators'] = clf.best_iteration
                    del parameters_model['early_stopping_rounds']
                    clf = xgb.XGBClassifier(**parameters_model)
                    clf.fit(X_train, y_train, verbose=True)
                elif model_type == 'XGBoost':
                    clf.fit(X_train.reset_index(drop=True), y_train.reset_index(drop=True))
                elif model_type == 'fcnn':
                    clf.fit(X_train.reset_index(drop=True).astype(np.float32).values,
                            y_train.values.ravel().astype(np.float32))
                else:
                    clf.fit(X_train.reset_index(drop=True), y_train.values.ravel())

                if model_type == 'fcnn':
                    y_score_train = clf.predict_proba(X_train.astype(np.float32).values)
                    y_pred_train = clf.predict(X_train.astype(np.float32).values)
                else:
                    y_score_train = clf.predict_proba(X_train)
                    y_pred_train = clf.predict(X_train)

                y_pred_train = pd.DataFrame(
                    np.hstack((y_pred_train.reshape((-1, 1)), y_score_train[:, 1].reshape((-1, 1)))),
                    columns=['class', 'class_prob'],
                    index=y_train.index)

                if model_type == 'fcnn':
                    y_score_test = clf.predict_proba(X_external_test.astype(np.float32).values)
                    y_pred_test = clf.predict(X_external_test.astype(np.float32).values)
                else:
                    y_score_test = clf.predict_proba(X_external_test)
                    y_pred_test = clf.predict(X_external_test)
                y_pred_test = pd.DataFrame(
                    np.hstack((y_pred_test.reshape((-1, 1)), y_score_test[:, 1].reshape((-1, 1)))),
                    columns=['class', 'class_prob'],
                    index=y_external_test.index)

                y_pred_train.to_csv(path.join(results_path, f'preds_trainval_external_{cv_outer_split}_{n}_{self.seed}.csv'))
                y_pred_test.to_csv(path.join(results_path, f'preds_test_external_{cv_outer_split}_{n}_{self.seed}.csv'))

                ### save the feature importance
                if model_type == 'XGBoost' or model_type == 'XGBoost_earlystopping':
                    feature_important = clf.get_booster().get_score(importance_type='weight')
                    keys = list(feature_important.keys())
                    values = list(feature_important.values())
                    feature_importance = pd.DataFrame(data=values, index=keys, columns=["score"])

                    feature_importance['score abs'] = feature_importance['score'].abs()
                    feature_importance = feature_importance.sort_values(by="score abs", ascending=False)

                    feature_importance.to_csv(
                        path.join(results_path, f'feature_importance_external_{cv_outer_split}_{self.seed}.csv'))
                elif model_type == 'logistic_regression':
                    keys = clf.feature_names_in_
                    values = clf.coef_.T
                    feature_importance = pd.DataFrame(data=values, index=keys, columns=["score"])

                    feature_importance['score abs'] = feature_importance['score'].abs()
                    feature_importance = feature_importance.sort_values(by="score abs", ascending=False)

                    feature_importance.to_csv(
                        path.join(results_path, f'feature_importance_external_{cv_outer_split}_{self.seed}.csv'))



                ### Record the final number of estimators ###
                parameters['n_epochs_stop'] = [[]]

                if model_type == 'fcnn':
                    ResultsTest.evaluate_model_static(clf=clf, data_X=X_external_test.astype(np.float32).values, data_y=y_external_test.astype(np.float32))
                    ResultsTestOCV.evaluate_model_static(clf=clf, data_X=X_external_test.astype(np.float32).values, data_y=y_external_test.astype(np.float32))
                else:
                    ResultsTest.evaluate_model_static(clf=clf, data_X=X_external_test,
                                                      data_y=y_external_test)
                    ResultsTestOCV.evaluate_model_static(clf=clf, data_X=X_external_test,
                                                         data_y=y_external_test)

                ResultsTestOCV.set_foldername(folder_path=results_path)
                ResultsTestOCV.update_parameters(parameters=parameters)
                ResultsTestOCV.aggregate_results()
                # print(f'ResultsTestOCV: {len(ResultsTestOCV.results["auroc"])}')
                ResultsTestOCV.update_best(results_path, n_cv=1, maximise='auroc', data_type='test', update=True)
                ResultsTestOCV.save_results(path_save=summary_results_path,
                                            filename=f'results_testOCV_{model_type}_{self.seed}.csv')

        if external_test:
            ResultsTest.set_foldername(folder_path=results_path)
            ResultsTest.update_parameters(parameters=parameters)
            ResultsTest.aggregate_results()
            # print(f'ResultsTest: {len(ResultsTest.results["auroc"])}')
            ResultsTest.update_best(results_path, n_cv=n_cv_outer, maximise='auroc', data_type='testExternal',
                                    update=True)
            ResultsTest.save_results(path_save=summary_results_path, filename=f'results_test_{model_type}_{self.seed}.csv')

        if internal_test:
            ResultsTestInnerCVModels.set_foldername(folder_path=results_path)
            ResultsTestInnerCVModels.update_parameters(parameters=parameters)
            ResultsTestInnerCVModels.aggregate_results()
            # print(f'ResultsTestInnerCVModels: {len(ResultsTestInnerCVModels.results["auroc"])}')
            ResultsTestInnerCVModels.update_best(results_path, n_cv=n_cv_outer, maximise='auroc',
                                                 data_type='testInternal', update=True)
            ResultsTestInnerCVModels.save_results(path_save=summary_results_path,
                                                  filename=f'results_test_innermodel_{model_type}_{self.seed}.csv')

        self.log_experiment_information(chunk_size=chunk_size,
                                        data_type=dataset_type,
                                        experiment_log_path=experiment_log_path,
                                        experiment_name=experiment_name,
                                        hyperparameter_search_type=experiments.search_type,
                                        model_type=model_type,
                                        n_cv_inner=n_cv_inner,
                                        n_cv_outer=n_cv_outer,
                                        n_experiments=experiments.n_experiments,
                                        patient_removed=[drop_patients],
                                        result_metric='AUC',
                                        result_validation=0,
                                        result_test_inner=0,
                                        result_test_outer=0,
                                        seed=self.seed,
                                        stratification_type=stratification,
                                        target_column=target_column)

class NestedCVPattern(NestedCV):

    def __init__(self, seed):
        self.seed = seed

    def run(self,
            experiments,
            n_cv_outer,
            n_cv_inner,
            target_column,
            imputation,
            model_type,
            los_target,
            dataset_type,
            chunk_size,
            total_data,
            dataset_types,
            los_cutoff,
            smoothing,
            demographic_path, save_path,
            positive_negative_only=True,
            collect_errors=False,
            internal_test=False,
            external_test=True):

        '''

        @param experiments:
        @param n_cv_outer:
        @param n_cv_inner:
        @param target_column:
        @param imputation:
        @param model_type: gaussian_process, logistic_regression, knn, naive_bayes, svm, xgboost, xgboost_earlystopping
        @param los_target:
        @param dataset_type:
        @param chunk_size:
        @param total_data:
        @param dataset_types:
        @param los_cutoff:
        @param smoothing:
        @param demographic_path:
        @param save_path:
        @param positive_negative_only:
        @param collect_errors:
        @param internal_test:
        @return:
        '''

        # Create a results obect to track the results of the outer loop
        ResultsTest = Results(model_type=model_type,
                              parameters={},
                              n_cv=n_cv_outer,
                              los_target=los_target,
                              dataset_type=dataset_type,
                              chunk_size=chunk_size,
                              total_data=total_data)

        ResultsTestInnerCVModels = Results(model_type=model_type,
                                           parameters={},
                                           n_cv=n_cv_outer,
                                           los_target=los_target,
                                           dataset_type=dataset_type,
                                           chunk_size=chunk_size,
                                           total_data=total_data)

        dataset_name = f'Finalmodelling_earlystopping_{imputation}_stratified_{True}_reduction_nestedCV_imputed_{imputation}'

        experiment_name = f'{model_type}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}'
        summary_results_path = path.join(
            '',
            dataset_name, dataset_type, f'prediction_amount_{chunk_size}', target_column, experiment_name)

        experiment_log_path = path.join(
            '',
            dataset_name, dataset_type, f'prediction_amount_{chunk_size}', target_column)

        # First conduct the outer loop
        for cv_outer_split in tqdm(range(n_cv_outer), desc='Outer loop progress', leave=False, colour='green',
                                   ncols=80):

                # Create a variable to monitor the best AUC
                AUC_best = 0

                # Keep track of the best model parameters
                model_params_best = {}
                params_best = {}

                ### Load the Demographic data and process it
                data_demographic = pd.read_csv(path.join(demographic_path, 'Demographics_combined.csv'))
                data_demographic_processed = process_demographic_static(demographic_data=data_demographic,
                                                                        onehot_encode=True)

                ResultsTestOCV = Results(model_type=model_type,
                                         parameters={},
                                         n_cv=1,
                                         los_target=los_target,
                                         dataset_type=dataset_type,
                                         chunk_size=chunk_size,
                                         total_data=total_data)

                # No for each hyperparameter experiment run the inner loop and collect the results
                for experiment in tqdm(range(experiments.n_experiments), desc='Inner loop progress', leave=False,
                                       colour='green', ncols=80):

                    save_folders_created = False
                    # These parameters are used for logging purposes
                    parameters = experiments.generate_parameters(n=experiment)
                    parameters['n_epochs_stop'] = [[]]
                    parameters['seed'] = [self.seed]
                    parameters["imputed"] = [imputation]
                    parameters["OuterCV IDX"] = [cv_outer_split]

                    folder_name = f'DATASET_{dataset_types[0].lower()}_TOTALDATA_24hrs_CHUNKSIZE_{chunk_size}hrs_IMPUTED_{parameters["imputed"][0]}_LOSCUTOFF_{los_cutoff}_SMOOTHING_{smoothing}_aggregation_{True}_aggregationfreq_{parameters["aggregation_freq"][0]}_mining_freq_{parameters["mining_frequency"][0]}'
                    load_path = path.join(save_path, folder_name)

                    data_Y = pd.read_csv(path.join(load_path, 'targets.csv'))
                    data_Y = data_Y[data_Y['chunk_idx'] == 0]
                    data_Y = data_Y.set_index('NUMBER')

                    # These parameters are used to control the sklearn model
                    parameters_model = experiments.generate_parameters_sklearn(n=experiment)

                    clfs = []

                    preds = []
                    ground_truths = []

                    # Create the results object to track the results of each experiment
                    ResultsTrain = Results(model_type=model_type,
                                           parameters=parameters,
                                           n_cv=n_cv_inner,
                                           los_target=los_target,
                                           dataset_type=dataset_type,
                                           chunk_size=chunk_size,
                                           total_data=total_data)

                    ResultsValidation = Results(model_type=model_type,
                                                parameters=parameters,
                                                n_cv=n_cv_inner,
                                                los_target=los_target,
                                                dataset_type=dataset_type,
                                                chunk_size=chunk_size,
                                                total_data=total_data)

                    ResultsTestCV = Results(model_type=model_type,
                                            parameters=parameters,
                                            n_cv=n_cv_inner,
                                            los_target=los_target,
                                            dataset_type=dataset_type,
                                            chunk_size=chunk_size,
                                            total_data=total_data)

                    # Run the inner loop
                    for n in range(n_cv_inner):

                        ### Create the save folders for models and results if this hasn't been done already ###
                        if save_folders_created == False:
                            dataset_name = dataset_name.split('.')[0]
                            results_path = create_results_folder_classification_static(dataset_name=dataset_name,
                                                                                       target=target_column,
                                                                                       chunk_size=chunk_size,
                                                                                       dataset_type=dataset_type,
                                                                                       model_type=experiment_name,
                                                                                       physiology_columns=None)

                            results_path_orig = results_path

                            model_path = create_model_folder_classification_static(dataset_name=dataset_name,
                                                                                   target=target_column,
                                                                                   chunk_size=chunk_size,
                                                                                   dataset_type=dataset_type,
                                                                                   model_type=experiment_name,
                                                                                   physiology_columns=None)

                            model_path_orig = model_path

                            save_folders_created = True

                        ### Filter the data sets using the relevent patient_ids ###
                        data_X_train = pd.read_csv(
                            path.join(load_path, f'encodings_train_outercv{cv_outer_split}_innercv{n}.csv'))
                        data_X_val = pd.read_csv(
                            path.join(load_path, f'encodings_validation_outercv{cv_outer_split}_innercv{n}.csv'))

                        if positive_negative_only:
                            columns = ['NUMBER']
                            for column in data_X_train.columns:
                                if 'positive' in column or 'negative' in column:
                                    columns.append(column)
                        else:
                            columns = data_X_train.columns

                        data_X_train = data_X_train[columns]
                        data_X_val = data_X_val[columns]

                        data_X_train = join_datasets(datasets=[data_X_train, data_demographic_processed], join_on='NUMBER')
                        data_X_val = join_datasets(datasets=[data_X_val, data_demographic_processed], join_on='NUMBER')

                        data_Y_train = data_Y[data_Y.index.isin(data_X_train.index.unique())]
                        data_Y_val = data_Y[data_Y.index.isin(data_X_val.index.unique())]

                        ### Convert the datasets ready for modelling ###
                        X_train, y_train = convert2static_input(data_X=data_X_train,
                                                                data_y=data_Y_train,
                                                                targets_column=target_column,
                                                                fillna=True,
                                                                drop_index=False)

                        X_validation, y_validation = convert2static_input(data_X=data_X_val,
                                                                          data_y=data_Y_val,
                                                                          targets_column=target_column,
                                                                          fillna=True,
                                                                          drop_index=False)

                        if internal_test:
                            data_X_internal_test = pd.read_csv(
                                path.join(load_path, f'encodings_test_outercv{cv_outer_split}_innercv{n}.csv'))

                            if positive_negative_only:
                                columns = ['NUMBER']
                                for column in data_X_internal_test.columns:
                                    if 'positive' in column or 'negative' in column:
                                        columns.append(column)

                            data_X_internal_test = data_X_internal_test[columns]

                            data_X_internal_test = join_datasets(
                                datasets=[data_X_internal_test, data_demographic_processed],
                                join_on='NUMBER')

                            data_Y_internal_test = data_Y[data_Y.index.isin(data_X_internal_test.index.unique())]

                            ### Convert the datasets ready for modelling ###
                            X_internal_test, y_internal_test = convert2static_input(data_X=data_X_internal_test,
                                                                                    data_y=data_Y_internal_test,
                                                                                    targets_column=target_column,
                                                                                    fillna=True,
                                                                                    drop_index=False)

                        X_train = X_train.replace([np.inf, -np.inf], np.nan)
                        X_validation = X_validation.replace([np.inf, -np.inf], np.nan)

                        if model_type != 'XGBoost' or model_type != 'XGBoost_earlystopping':
                            X_train_cols = X_train.columns
                            X_validation_cols = X_validation.columns

                            X_train_idx = X_train.index
                            X_validation_idx = X_validation.index

                            ### Apply feature scalling and fill any missing values with the training mean
                            scaler = StandardScaler()
                            X_train = X_train.fillna(0)
                            X_validation = X_validation.fillna(0)
                            # X_train = X_train.fillna(np.nanmean(X_train))
                            # X_validation = X_validation.fillna(np.nanmean(X_validation))

                            X_train = scaler.fit_transform(X_train)
                            X_validation = scaler.transform(X_validation)

                            X_train = pd.DataFrame(X_train, columns=X_train_cols, index=X_train_idx)
                            X_validation = pd.DataFrame(X_validation, columns=X_validation_cols, index=X_validation_idx)

                        X_train = X_train.sort_index(ascending=True)
                        y_train = y_train.sort_index(ascending=True)

                        X_validation = X_validation.sort_index(ascending=True)
                        y_validation = y_validation.sort_index(ascending=True)

                        if internal_test:
                            X_internal_test = X_internal_test.replace([np.inf, -np.inf], np.nan)
                            if model_type != 'XGBoost' or model_type != 'XGBoost_earlystopping':
                                X_internal_test_cols = X_internal_test.columns
                                X_internal_test_idx = X_internal_test.index
                                ### Apply feature scalling and fill any missing values with the training mean
                                X_internal_test = X_internal_test.fillna(np.nanmean(X_train))
                                X_internal_test = X_internal_test.fillna(0)
                                X_internal_test = scaler.transform(X_internal_test)
                                X_internal_test = pd.DataFrame(X_internal_test, columns=X_internal_test_cols,
                                                               index=X_internal_test_idx)
                            X_internal_test = X_internal_test.sort_index(ascending=True)
                            y_internal_test = y_internal_test.sort_index(ascending=True)

                        ### Create the scale position_weight used for class balancing in training ###
                        scale_pos_weight = y_train[y_train == 0].shape[0] / y_train[y_train == 1].shape[0]

                        # print(X_train)

                        ### Create the classifier ###
                        if model_type == 'XGBoost':
                            ### Specify the extra XGBoost model parameters needed for training ###
                            parameters_model['scale_pos_weight'] = scale_pos_weight
                            parameters_model['tree_method'] = 'gpu_hist'
                            parameters_model['eval_metric'] = 'auc'
                            parameters_model['max_bin'] = 256
                            parameters_model['gpu_id'] = 0
                            parameters_model['random_state'] = self.seed
                            parameters_model['verbosity'] = 0
                            parameters_model['n_estimators'] = experiments.experiments['n_estimators'][experiment]
                            clf = xgb.XGBClassifier(**parameters_model)
                        elif model_type == 'XGBoost_earlystopping':
                            ### Specify the extra XGBoost model parameters needed for training ###
                            parameters_model['scale_pos_weight'] = scale_pos_weight
                            parameters_model['tree_method'] = 'gpu_hist'
                            parameters_model['eval_metric'] = 'auc'
                            parameters_model['max_bin'] = 256
                            parameters_model['gpu_id'] = 0
                            parameters_model['random_state'] = self.seed
                            parameters_model['verbosity'] = 0
                            parameters_model['n_estimators'] = experiments.experiments['n_estimators'][experiment]
                            parameters_model['early_stopping_rounds'] = 10
                            clf = xgb.XGBClassifier(**parameters_model)
                        elif model_type == 'logistic_regression':
                            clf = LogisticRegression(**parameters_model)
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
                            clf = KNeighborsClassifier(**parameters_model)
                        elif model_type == 'naive_bayes':
                            clf = GaussianNB(**parameters_model)

                        elif model_type == 'fcnn':
                            lr = parameters['lr']
                            max_epochs = parameters['max_epochs']

                            del parameters_model['lr']
                            del parameters_model['max_epochs']
                            device = 'cuda' if torch.cuda.is_available() else 'cpu'
                            parameters_model['input_dim'] = X_train.shape[1]
                            ClassificationModuleObj = ClassificationModule(**parameters_model)
                            callbacks = []

                            clf = NeuralNetBinaryClassifier(
                                ClassificationModuleObj,
                                criterion=torch.nn.BCEWithLogitsLoss,
                                optimizer=torch.optim.Adam,
                                max_epochs=max_epochs,
                                lr=lr,
                                device=device,
                                callbacks=callbacks,
                                verbose=0
                            )

                        ### Train the model with/without early stopping ###
                        if model_type == 'XGBoost_earlystopping':
                            eval_set = [(X_validation, y_validation)]
                            clf.fit(X_train, y_train, eval_set=eval_set, verbose=False)
                            parameters['n_epochs_stop'][0].append(clf.best_iteration)
                            # parameters_model['early_stopping_rounds'] = 25
                            parameters_model['n_estimators'] = clf.best_iteration
                            del parameters_model['early_stopping_rounds']
                            clf = xgb.XGBClassifier(**parameters_model)
                            clf.fit(X_train, y_train, verbose=True)
                        elif model_type == 'XGBoost':
                            clf.fit(X_train.reset_index(drop=True), y_train.reset_index(drop=True))
                        else:
                            clf.fit(X_train.reset_index(drop=True).astype(np.float32), y_train.values.ravel().astype(np.float32))

                        #### Save the predictions
                        y_score_train = clf.predict_proba(X_train)
                        y_pred_train = clf.predict(X_train)
                        y_pred_train = pd.DataFrame(
                            np.hstack((y_pred_train.reshape((-1, 1)), y_score_train[:, 1].reshape((-1, 1)))),
                            columns=['class', 'class_prob'],
                            index=y_train.index)

                        y_score_validation = clf.predict_proba(X_validation)
                        y_pred_validation = clf.predict(X_validation)
                        y_pred_val = pd.DataFrame(
                            np.hstack((y_pred_validation.reshape((-1, 1)), y_score_validation[:, 1].reshape((-1, 1)))),
                            columns=['class', 'class_prob'],
                            index=y_validation.index)

                        y_pred_train.to_csv(
                            path.join(results_path, f'preds_train_{cv_outer_split}_{n}_{self.seed}.csv'))
                        y_pred_val.to_csv(path.join(results_path, f'preds_val_{cv_outer_split}_{n}_{self.seed}.csv'))

                        if internal_test:
                            y_score_test = clf.predict_proba(X_internal_test)
                            y_pred_test = clf.predict(X_internal_test)
                            y_pred_test = pd.DataFrame(
                                np.hstack((y_pred_test.reshape((-1, 1)), y_score_test[:, 1].reshape((-1, 1)))),
                                columns=['class', 'class_prob'],
                                index=y_internal_test.index)
                            y_pred_test.to_csv(
                                path.join(results_path, f'preds_test_{cv_outer_split}_{n}_{self.seed}.csv'))

                        ### save the feature importance
                        if model_type == 'XGBoost' or model_type == 'XGBoost_earlystopping':
                            feature_important = clf.get_booster().get_score(importance_type='weight')
                            keys = list(feature_important.keys())
                            values = list(feature_important.values())
                            feature_importance = pd.DataFrame(data=values, index=keys, columns=["score"])

                            feature_importance['score abs'] = feature_importance['score'].abs()
                            feature_importance = feature_importance.sort_values(by="score abs", ascending=False)

                            feature_importance.to_csv(path.join(results_path,
                                                                f'feature_importance_internal_{cv_outer_split}_{n}_{self.seed}.csv'))
                        elif model_type == 'logistic_regression':
                            keys = clf.feature_names_in_
                            values = clf.coef_.T
                            feature_importance = pd.DataFrame(data=values, index=keys, columns=["score"])

                            feature_importance['score abs'] = feature_importance['score'].abs()
                            feature_importance = feature_importance.sort_values(by="score abs", ascending=False)

                            feature_importance.to_csv(path.join(results_path,
                                                                f'feature_importance_internal_{cv_outer_split}_{n}_{self.seed}.csv'))

                        ### Add the classifier to the list of classifiers used in CV ###
                        clfs.append(clf)

                        ResultsTrain.evaluate_model_static(clf=clf,
                                                           data_X=X_train.astype(np.float32),
                                                           data_y=y_train.astype(np.float32))

                        ResultsValidation.evaluate_model_static(clf=clf,
                                                                data_X=X_validation.astype(np.float32),
                                                                data_y=y_validation.astype(np.float32))

                        if internal_test:
                            ResultsTestCV.evaluate_model_static(clf=clf,
                                                                data_X=X_internal_test.astype(np.float32),
                                                                data_y=y_internal_test.astype(np.float32))

                            ResultsTestInnerCVModels.evaluate_model_static(clf=clf, data_X=X_internal_test.astype(np.float32),
                                                                           data_y=y_internal_test.astype(np.float32))

                    ### Process all of the results after CV is completed ###
                    ResultsTrain.set_foldername(folder_path=results_path)
                    ResultsValidation.set_foldername(folder_path=results_path)

                    ResultsTrain.update_parameters(parameters=parameters)
                    ResultsValidation.update_parameters(parameters=parameters)

                    ResultsTrain.aggregate_results()
                    ResultsValidation.aggregate_results()

                    update_best = ResultsValidation.check_update_best(maximise='auroc')

                    ResultsTrain.update_best(results_path, n_cv=n_cv_inner, maximise='auroc', data_type='train',
                                             update=True)
                    ResultsValidation.update_best(results_path, n_cv=n_cv_inner, maximise='auroc', data_type='validationCV',
                                                  update=True)

                    ResultsTrain.save_results(path_save=summary_results_path, filename='results_train_xgboost.csv')
                    ResultsValidation.save_results(path_save=summary_results_path,
                                                   filename='results_validationcv_xgboost.csv')

                    if internal_test:
                        ResultsTestCV.set_foldername(folder_path=results_path)
                        ResultsTestCV.update_parameters(parameters=parameters)
                        ResultsTestCV.aggregate_results()
                        ResultsTestCV.update_best(results_path, n_cv=n_cv_inner, maximise='auroc', data_type='testcv',
                                                  update=True)

                        ResultsTestCV.save_results(path_save=summary_results_path,
                                                   filename='results_test_innercv_xgboost.csv')

                    if ResultsValidation.results_best['auroc']['mean'] > AUC_best:
                        AUC_best = ResultsValidation.results_best['auroc']['mean']
                        model_params_best[cv_outer_split] = parameters_model
                        params_best[cv_outer_split] = parameters
                        clfs_best = deepcopy(clfs)

                if internal_test:
                    for clf in clfs_best:
                        ResultsTestInnerCVModels.evaluate_model_static(clf=clf,
                                                                       data_X=X_internal_test.astype(np.float32),
                                                                       data_y=y_internal_test.astype(np.float32))

                # Now retrain on all the data and test on the outer loop held out test  with the best model
                if external_test:

                    data_X_train = pd.read_csv(path.join(load_path, f'encodings_trainval_outercv{cv_outer_split}.csv'))
                    data_X_test = pd.read_csv(path.join(load_path, f'encodings_test_outercv{cv_outer_split}.csv'))

                    if positive_negative_only:
                        columns = ['NUMBER']
                        for column in data_X_train.columns:
                            if 'positive' in column or 'negative' in column:
                                columns.append(column)
                    else:
                        columns = data_X_train.columns

                    data_X_train = data_X_train[columns]
                    data_X_test = data_X_test[columns]

                    data_X_train = join_datasets(datasets=[data_X_train, data_demographic_processed], join_on='NUMBER')
                    data_X_outer_test = join_datasets(datasets=[data_X_test, data_demographic_processed], join_on='NUMBER')

                    data_Y_train = data_Y[data_Y.index.isin(data_X_train.index.unique())]
                    data_Y_outer_test = data_Y[data_Y.index.isin(data_X_outer_test.index.unique())]

                    # print(data_X_outer_test)
                    # print(data_Y_outer_test)

                    ### Process the datasets ###
                    X_train, y_train = convert2static_input(data_X=data_X_train,
                                                            data_y=data_Y_train,
                                                            targets_column=target_column,
                                                            fillna=True,
                                                            drop_index=False)

                    X_external_test, y_external_test = convert2static_input(data_X=data_X_outer_test,
                                                                            data_y=data_Y_outer_test,
                                                                            targets_column=target_column,
                                                                            fillna=True,
                                                                            drop_index=False)

                    X_train = X_train.replace([np.inf, -np.inf], np.nan)
                    X_external_test = X_external_test.replace([np.inf, -np.inf], np.nan)
                    if model_type != 'XGBoost' or model_type != 'XGBoost_earlystopping':
                        ### Scale and fill any missing data using the training data ###
                        scaler = StandardScaler()

                        X_train = X_train.fillna(np.nanmean(X_train))
                        X_external_test = X_external_test.fillna(np.nanmean(X_external_test))

                        X_train = X_train.fillna(0)
                        X_external_test = X_external_test.fillna(0)

                        X_train_cols = X_train.columns
                        X_external_test_cols = X_external_test.columns

                        X_train_idx = X_train.index
                        X_external_test_idx = X_external_test.index

                        X_train = scaler.fit_transform(X_train)
                        X_external_test = scaler.transform(X_external_test)

                        X_train = pd.DataFrame(X_train, columns=X_train_cols, index=X_train_idx)
                        X_external_test = pd.DataFrame(X_external_test, columns=X_external_test_cols,
                                                       index=X_external_test_idx)

                    parameters_model = model_params_best[cv_outer_split]
                    parameters = params_best[cv_outer_split]

                    ResultsTest.update_parameters_outerfolds(parameters=parameters_model, cv=cv_outer_split)

                    ### Define class balance and evaluation set ###
                    scale_pos_weight = y_train[y_train == 0].shape[0] / y_train[y_train == 1].shape[0]

                    X_train = X_train.sort_index(ascending=True)
                    y_train = y_train.sort_index(ascending=True)

                    X_external_test = X_external_test.sort_index(ascending=True)
                    y_external_test = y_external_test.sort_index(ascending=True)

                    ### Create the classifier ###
                    if model_type == 'XGBoost':
                        parameters_model['scale_pos_weight'] = scale_pos_weight
                        parameters_model['scale_pos_weight'] = scale_pos_weight
                        clf = xgb.XGBClassifier(**parameters_model)
                    elif model_type == 'XGBoost_earlystopping':
                        parameters_model['scale_pos_weight'] = scale_pos_weight
                        parameters_model['scale_pos_weight'] = scale_pos_weight
                        clf = xgb.XGBClassifier(**parameters_model)
                    elif model_type == 'logistic_regression':
                        clf = LogisticRegression(**parameters_model)
                    elif model_type == 'gaussian_process':
                        clf = GaussianProcessClassifier(**parameters_model)
                    elif model_type == 'svm':
                        clf_svm = SVC(**parameters_model)
                        clf = CalibratedClassifierCV(clf_svm)
                    elif model_type == 'knn':
                        clf = KNeighborsClassifier(**parameters_model)
                    elif model_type == 'naive_bayes':
                        clf = GaussianNB(**parameters_model)
                    elif model_type == 'fcnn':
                        device = 'cuda' if torch.cuda.is_available() else 'cpu'
                        parameters_model['input_dim'] = X_train.shape[1]
                        ClassificationModuleObj = ClassificationModule(**parameters_model)
                        callbacks = []

                        clf = NeuralNetBinaryClassifier(
                            ClassificationModuleObj,
                            criterion=torch.nn.BCEWithLogitsLoss,
                            optimizer=torch.optim.Adam,
                            max_epochs=max_epochs,
                            lr=lr,
                            device=device,
                            callbacks=callbacks,
                            verbose=0
                        )

                    ### Train the model with/without early stopping ###
                    if model_type == 'XGBoost_earlystopping':
                        eval_set = [(X_validation, y_validation)]
                        clf.fit(X_train, y_train, eval_set=eval_set, verbose=False)
                        parameters['n_epochs_stop'][0].append(clf.best_iteration)
                        # parameters_model['early_stopping_rounds'] = 25
                        parameters_model['n_estimators'] = clf.best_iteration
                        del parameters_model['early_stopping_rounds']
                        clf = xgb.XGBClassifier(**parameters_model)
                        clf.fit(X_train, y_train, verbose=True)
                    elif model_type == 'XGBoost':
                        clf.fit(X_train.reset_index(drop=True), y_train.reset_index(drop=True))
                    else:
                        clf.fit(X_train.reset_index(drop=True).astype(np.float32), y_train.values.ravel().astype(np.float32))

                    y_score_train = clf.predict_proba(X_train)
                    y_pred_train = clf.predict(X_train)
                    y_pred_train = pd.DataFrame(
                        np.hstack((y_pred_train.reshape((-1, 1)), y_score_train[:, 1].reshape((-1, 1)))),
                        columns=['class', 'class_prob'],
                        index=y_train.index)

                    y_score_test = clf.predict_proba(X_external_test)
                    y_pred_test = clf.predict(X_external_test)

                    # print(y_score_test.shape, y_pred_test.shape, y_external_test.shape)
                    y_pred_test = pd.DataFrame(
                        np.hstack((y_pred_test.reshape((-1, 1)), y_score_test[:, 1].reshape((-1, 1)))),
                        columns=['class', 'class_prob'],
                        index=y_external_test.index)

                    y_pred_train.to_csv(
                        path.join(results_path, f'preds_trainval_external_{cv_outer_split}_{n}_{self.seed}.csv'))
                    y_pred_test.to_csv(
                        path.join(results_path, f'preds_test_external_{cv_outer_split}_{n}_{self.seed}.csv'))

                    ### save the feature importance
                    if model_type == 'XGBoost' or model_type == 'XGBoost_earlystopping':
                        feature_important = clf.get_booster().get_score(importance_type='weight')
                        keys = list(feature_important.keys())
                        values = list(feature_important.values())
                        feature_importance = pd.DataFrame(data=values, index=keys, columns=["score"])

                        feature_importance['score abs'] = feature_importance['score'].abs()
                        feature_importance = feature_importance.sort_values(by="score abs", ascending=False)

                        feature_importance.to_csv(
                            path.join(results_path, f'feature_importance_external_{cv_outer_split}_{self.seed}.csv'))
                    elif model_type == 'logistic_regression':
                        keys = clf.feature_names_in_
                        values = clf.coef_.T
                        feature_importance = pd.DataFrame(data=values, index=keys, columns=["score"])

                        feature_importance['score abs'] = feature_importance['score'].abs()
                        feature_importance = feature_importance.sort_values(by="score abs", ascending=False)

                        feature_importance.to_csv(
                            path.join(results_path, f'feature_importance_external_{cv_outer_split}_{self.seed}.csv'))

                    ### Record the final number of estimators ###
                    parameters['n_epochs_stop'] = [[]]
                    # parameters['n_epochs_stop'][0].append(clf.best_ntree_limit)

                    ResultsTest.evaluate_model_static(clf=clf, data_X=X_external_test.astype(np.float32), data_y=y_external_test.astype(np.float32))

                    ResultsTestOCV.evaluate_model_static(clf=clf, data_X=X_external_test.astype(np.float32), data_y=y_external_test.astype(np.float32))
                    ResultsTestOCV.set_foldername(folder_path=results_path)
                    ResultsTestOCV.update_parameters(parameters=parameters)
                    ResultsTestOCV.aggregate_results()
                    # print(f'ResultsTestOCV: {len(ResultsTestOCV.results["auroc"])}')
                    ResultsTestOCV.update_best(results_path, n_cv=1, maximise='auroc', data_type='test', update=True)
                    ResultsTestOCV.save_results(path_save=summary_results_path,
                                                filename=f'results_testOCV_xgboost_{self.seed}.csv')

        if external_test:
            ResultsTest.set_foldername(folder_path=results_path)
            ResultsTest.update_parameters(parameters=parameters)
            ResultsTest.aggregate_results()
            # print(f'ResultsTest: {len(ResultsTest.results["auroc"])}')
            ResultsTest.update_best(results_path, n_cv=n_cv_outer, maximise='auroc', data_type='testExternal',
                                    update=True)
            ResultsTest.save_results(path_save=summary_results_path, filename=f'results_test_xgboost_{self.seed}.csv')

        if internal_test:
            ResultsTestInnerCVModels.set_foldername(folder_path=results_path)
            ResultsTestInnerCVModels.update_parameters(parameters=parameters)
            ResultsTestInnerCVModels.aggregate_results()
            # print(f'ResultsTestInnerCVModels: {len(ResultsTestInnerCVModels.results["auroc"])}')
            ResultsTestInnerCVModels.update_best(results_path, n_cv=n_cv_outer, maximise='auroc',
                                                 data_type='testInternal', update=True)
            ResultsTestInnerCVModels.save_results(path_save=summary_results_path,
                                                  filename=f'results_test_innermodel_xgboost_{self.seed}.csv')

        self.log_experiment_information(chunk_size=chunk_size,
                                        data_type=dataset_type,
                                        experiment_log_path=experiment_log_path,
                                        experiment_name=experiment_name,
                                        hyperparameter_search_type=experiments.search_type,
                                        model_type=model_type,
                                        n_cv_inner=n_cv_inner,
                                        n_cv_outer=n_cv_outer,
                                        n_experiments=experiments.n_experiments,
                                        patient_removed=[],
                                        result_metric='AUC',
                                        result_validation=0,
                                        result_test_inner=0,
                                        result_test_outer=0,
                                        seed=self.seed,
                                        stratification_type='balanced',
                                        target_column=target_column)

class NestedCVSequence(NestedCV):

    def __init__(self, seed):
        self.seed = seed

    def run(self,
            data_X,
            data_Y,
            experiments,
            n_cv_outer,
            n_cv_inner,
            target_column,
            imputation,
            model_type,
            los_target,
            dataset_type,
            chunk_size,
            chunk_size_timeseries,
            total_data,
            stratification,
            debugging=False,
            drop_patients=[],
            internal_test=False,
            external_test=True):

        early_stopping = False
        data_X = data_X.drop(drop_patients, axis=0, errors='ignore')
        data_Y = data_Y.drop(drop_patients, axis=0, errors='ignore')

        data_X = data_X.sort_index(ascending=True)
        data_Y = data_Y.sort_index(ascending=True)

        data_X_orig = copy.deepcopy(data_X)
        data_Y_orig = copy.deepcopy(data_Y)

        dataset_type = dataset_type + '_' + str(chunk_size_timeseries)

        if stratification == 'balanced':
            outer_splits = self.create_stratified_cvs(data=data_Y,
                                                      target_column=target_column,
                                                      n_cv=n_cv_outer,
                                                      shuffle=True)
        elif stratification == 'random':
            outer_splits = self.create_cvs(data=data_Y,
                                           n_cv=n_cv_outer,
                                           shuffle=True)

        # Create a results object to track the test performance based on the OUTER loop cv models
        ResultsTest = Results(model_type=model_type,
                              parameters={},
                              n_cv=n_cv_outer,
                              los_target=los_target,
                              dataset_type=dataset_type,
                              chunk_size=chunk_size,
                              total_data=total_data)

        # Create a results object to track the test performance based on the INNER loop cv models
        ResultsTestInnerCVModels = Results(model_type=model_type,
                                           parameters={},
                                           n_cv=n_cv_outer,
                                           los_target=los_target,
                                           dataset_type=dataset_type,
                                           chunk_size=chunk_size,
                                           total_data=total_data)

        dataset_name = f'Finalmodelling_earlystopping_{imputation}_stratified_{True}_reduction_nestedCV_imputed_{imputation}'

        experiment_name = f'{model_type}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}'
        summary_results_path = path.join(
            '',
            dataset_name, dataset_type, f'prediction_amount_{chunk_size}', target_column, experiment_name)
        experiment_log_path = path.join(
            '',
            dataset_name, dataset_type, f'prediction_amount_{chunk_size}', target_column)

        # First conduct the outer loop
        for cv_outer_split in tqdm(range(n_cv_outer), desc='Outer loop progress', leave=False, colour='green',
                                   ncols=80):

            data_X_outer_trainval = data_X[data_X.index.isin(outer_splits[cv_outer_split][0])].copy()
            data_Y_outer_trainval = data_Y[data_Y.index.isin(outer_splits[cv_outer_split][0])].copy()
            patient_ids_trainval = list(data_Y_outer_trainval.index)

            data_X_outer_test = data_X[data_X.index.isin(outer_splits[cv_outer_split][1])].copy()
            data_Y_outer_test = data_Y[data_Y.index.isin(outer_splits[cv_outer_split][1])].copy()
            patient_ids_test = list(data_Y_outer_test.index)

            # Create a variable to monitor the best AUC
            AUC_best = 0

            # Keep track of the best model parameters
            params_best = {}
            experiment_best = 0

            # Create a results object to track the test performance based on the individual OUTER loop cv models, i.e. the
            # average performance of these results should be the same as the result in ResultsTest
            ResultsTestOCV = Results(model_type=model_type,
                                     parameters={},
                                     n_cv=1,
                                     los_target=los_target,
                                     dataset_type=dataset_type,
                                     chunk_size=chunk_size,
                                     total_data=total_data)

            # No for each hyperparameter experiment run the inner loop and collect the results
            for experiment in tqdm(range(experiments.n_experiments), desc='Inner loop progress', leave=False,
                                   colour='green', ncols=80):

                save_folders_created = False

                clfs = []

                parameters = experiments.generate_parameters(n=experiment)
                parameters['n_epochs_stop'] = [[]]
                parameters['seed'] = [self.seed]
                parameters["imputed"] = [imputation]

                batch_size = int(parameters['batch_size'][0])
                hidden_size = int(parameters['hidden_size'][0])
                num_layers = int(parameters['num_layers'][0])
                if num_layers > 1:
                    dropout = parameters['dropout'][0]
                else:
                    dropout = 0
                    parameters['dropout'][0] = 0
                lr = parameters['lr'][0]
                n_epochs = int(parameters['n_epochs'][0])
                parameters['seed'] = [self.seed]
                parameters["imputed"] = [imputation]

                # Create the results object to track the results of each experiment
                ResultsTrain = Results(model_type=model_type,
                                       parameters=parameters,
                                       n_cv=n_cv_inner,
                                       los_target=los_target,
                                       dataset_type=dataset_type,
                                       chunk_size=chunk_size,
                                       total_data=total_data)

                ResultsValidation = Results(model_type=model_type,
                                            parameters=parameters,
                                            n_cv=n_cv_inner,
                                            los_target=los_target,
                                            dataset_type=dataset_type,
                                            chunk_size=chunk_size,
                                            total_data=total_data)

                ResultsTestCV = Results(model_type=model_type,
                                        parameters=parameters,
                                        n_cv=n_cv_inner,
                                        los_target=los_target,
                                        dataset_type=dataset_type,
                                        chunk_size=chunk_size,
                                        total_data=total_data)

                # print(ResultsValidation.results_best)

                ### Split the CV data into independent train and validation splits
                patient_ids_trainval_cv = deepcopy(patient_ids_trainval)
                if stratification == 'balanced':
                    inner_splits = self.create_stratified_cvs(data=data_Y[data_Y.index.isin(patient_ids_trainval_cv)],
                                                              target_column=target_column,
                                                              n_cv=n_cv_inner,
                                                              shuffle=True)
                elif stratification == 'random':
                    inner_splits = self.create_cvs(data=data_Y[data_Y.index.isin(patient_ids_trainval_cv)],
                                                   n_cv=n_cv_inner,
                                                   shuffle=True)

                # Run the inner loop
                for n in range(n_cv_inner):


                    ### Create the save folders for models and results if this hasn't been done already ###
                    if save_folders_created == False:
                        dataset_name = dataset_name.split('.')[0]
                        results_path = create_results_folder_classification_static(dataset_name=dataset_name,
                                                                                   target=target_column,
                                                                                   chunk_size=chunk_size,
                                                                                   dataset_type=dataset_type,
                                                                                   model_type=experiment_name,
                                                                                   physiology_columns=None)

                        results_path_orig = results_path

                        model_path = create_model_folder_classification_static(dataset_name=dataset_name,
                                                                               target=target_column,
                                                                               chunk_size=chunk_size,
                                                                               dataset_type=dataset_type,
                                                                               model_type=experiment_name,
                                                                               physiology_columns=None)

                        model_path_orig = model_path

                        save_folders_created = True

                    # parameters_model = deepcopy(parameters_model_orig)

                    patient_ids_train = inner_splits[n][0]
                    patient_ids_val = inner_splits[n][1]

                    ### Filter the data sets using the relevent patient_ids ###
                    data_X_train = data_X_outer_trainval[data_X_outer_trainval.index.isin(patient_ids_train)]
                    data_X_val = data_X_outer_trainval[data_X_outer_trainval.index.isin(patient_ids_val)]

                    data_Y_train = data_Y_outer_trainval[data_Y_outer_trainval.index.isin(patient_ids_train)]
                    data_Y_val = data_Y_outer_trainval[data_Y_outer_trainval.index.isin(patient_ids_val)]

                    scaler = StandardScaler()

                    # print(list(data_X_train.columns ))
                    # print(data_X_train.dtypes)
                    # with pd.option_context('display.max_rows', None, 'display.max_columns', None):
                    #     print(data_X_train.dtypes)

                    X_train, y_train, scaler = ConverRawt2LSTMinput(timeseries_X=data_X_train,
                                                                    timeseries_Y=data_Y_train[
                                                                        data_Y_train['chunk_idx'] == 0],
                                                                    targets_column=target_column,
                                                                    y_pad=True,
                                                                    fillna=True,
                                                                    scale=True,
                                                                    scaler=scaler,
                                                                    scaler_fit=True)

                    X_validation, y_validation, scaler = ConverRawt2LSTMinput(timeseries_X=data_X_val,
                                                                timeseries_Y=data_Y_val[data_Y_val['chunk_idx'] == 0],
                                                                targets_column=target_column,
                                                                y_pad=True,
                                                                fillna=True,
                                                                scale=True,
                                                                scaler=scaler,
                                                                scaler_fit=False)

                    if internal_test:
                        data_X_internal_test = data_X[data_X.index.isin(patient_ids_test)].copy()
                        data_Y_internal_test = data_Y[data_Y.index.isin(patient_ids_test)].copy()

                        # X_internal_test, y_internal_test = convert2static_input(data_X=data_X_internal_test,
                        #                                                         data_y=data_Y_internal_test,
                        #                                                         targets_column=target_column,
                        #                                                         fillna=True,
                        #                                                         drop_index=False)

                        X_internal_test, y_internal_test, scaler = ConverRawt2LSTMinput(timeseries_X=data_X_internal_test,
                                                                    timeseries_Y=data_Y_internal_test[
                                                                        data_Y_internal_test['chunk_idx'] == 0],
                                                                    targets_column=target_column,
                                                                    y_pad=True,
                                                                    fillna=True,
                                                                    scale=True,
                                                                    scaler=scaler,
                                                                    scaler_fit=False)

                    X_train[X_train == -np.inf] = 0
                    X_train[X_train == np.inf] = 0
                    X_train[np.isnan(X_train)] = 0

                    X_validation[X_validation == -np.inf] = 0
                    X_validation[X_validation == np.inf] = 0
                    X_validation[np.isnan(X_validation)] = 0

                    if internal_test:
                        X_internal_test[X_internal_test == -np.inf] = 0
                        X_internal_test[X_internal_test == np.inf] = 0
                        X_internal_test[np.isnan(X_internal_test)] = 0

                    if debugging:
                        check_dataset_integrity(data_set_1=X_train, data_set_2=y_train, dataset_type='training_cv')
                        check_dataset_integrity(data_set_1=X_validation, data_set_2=y_validation,
                                                dataset_type='validation_cv')
                        check_dataset_integrity(data_set_1=X_internal_test, data_set_2=y_internal_test,
                                                dataset_type='test_cv')

                    train_dataset = SequenceDataset(X_train, y_train)  # dataloader
                    train_loader = DataLoader(train_dataset, shuffle=True, batch_size=batch_size)

                    validation_dataset = SequenceDataset(X_validation, y_validation)  # dataloader
                    validation_loader = DataLoader(validation_dataset, shuffle=True, batch_size=batch_size)

                    internal_test_dataset = SequenceDataset(X_internal_test, y_internal_test)  # dataloader
                    internal_test_loader = DataLoader(internal_test_dataset, shuffle=True, batch_size=batch_size)

                    # Create the LSTM classifier
                    clf = LSTMModel(input_size=X_train.shape[-1],
                                    hidden_size=hidden_size,
                                    output_size=1,
                                    num_layers=num_layers,
                                    learning_rate=lr,
                                    batch_first=True,
                                    bidirectional=True,
                                    dropout_prob=dropout,
                                    device='GPU',
                                    seed=self.seed)

                    clf.fit(loader_train=train_loader,
                            loader_val=validation_loader,
                            n_epochs=n_epochs,
                            update_freq=1,
                            early_stopping=early_stopping,
                            patience=100,
                            verbose=False,
                            plotting=False)

                    ### save the feature importance
                    if model_type == 'XGBoost' or model_type == 'XGBoost_earlystopping':
                        feature_important = clf.get_booster().get_score(importance_type='weight')
                        keys = list(feature_important.keys())
                        values = list(feature_important.values())
                        feature_importance = pd.DataFrame(data=values, index=keys, columns=["score"])

                        feature_importance['score abs'] = feature_importance['score'].abs()
                        feature_importance = feature_importance.sort_values(by="score abs", ascending=False)

                        feature_importance.to_csv(path.join(results_path,
                                                            f'feature_importance_internal_{cv_outer_split}_{n}_{self.seed}.csv'))
                    elif model_type == 'logistic_regression':
                        keys = clf.feature_names_in_
                        values = clf.coef_.T
                        feature_importance = pd.DataFrame(data=values, index=keys, columns=["score"])

                        feature_importance['score abs'] = feature_importance['score'].abs()
                        feature_importance = feature_importance.sort_values(by="score abs", ascending=False)

                        feature_importance.to_csv(path.join(results_path,
                                                            f'feature_importance_internal_{cv_outer_split}_{n}_{self.seed}.csv'))



                    ### Add the classifier to the list of classifiers used in CV ###
                    clfs.append(clf)

                    ResultsTrain.evaluate_model(clf=clf,
                                                dataloader=train_loader,
                                                maximise='auroc')

                    ResultsValidation.evaluate_model(clf=clf,
                                                     dataloader=validation_loader,
                                                     maximise='auroc')

                    if internal_test:
                        ResultsTestCV.evaluate_model(clf=clf,
                                                     dataloader=internal_test_loader,
                                                     maximise='auroc')

                ### Process all of the results after CV is completed ###
                ResultsTrain.set_foldername(folder_path=results_path)
                ResultsValidation.set_foldername(folder_path=results_path)

                ResultsTrain.update_parameters(parameters=parameters)
                ResultsValidation.update_parameters(parameters=parameters)

                ResultsTrain.aggregate_results()
                ResultsValidation.aggregate_results()
                ResultsTestCV.aggregate_results()

                update_best = ResultsValidation.check_update_best(maximise='auroc')

                ResultsTrain.update_best(results_path, n_cv=n_cv_inner, maximise='auroc', data_type='train',
                                         update=True)
                ResultsValidation.update_best(results_path, n_cv=n_cv_inner, maximise='auroc', data_type='validationCV',
                                              update=True)
                ResultsTestCV.update_best(results_path, n_cv=n_cv_inner, maximise='auroc', data_type='test',
                                          update=True)

                ResultsTrain.save_results(path_save=summary_results_path,
                                          filename=f'results_train_xgboost_{self.seed}.csv')
                ResultsValidation.save_results(path_save=summary_results_path,
                                               filename=f'results_validationcv_{model_type}_{self.seed}.csv')

                if internal_test:
                    ResultsTestCV.set_foldername(folder_path=results_path)
                    ResultsTestCV.update_parameters(parameters=parameters)
                    ResultsTestCV.aggregate_results()
                    ResultsTestCV.update_best(results_path, n_cv=n_cv_inner, maximise='auroc', data_type='testcv',
                                              update=True)

                    ResultsTestCV.save_results(path_save=summary_results_path,
                                               filename=f'results_test_innercv_{model_type}_{self.seed}.csv')

                if ResultsValidation.results_best['auroc']['mean'] > AUC_best:
                    AUC_best = ResultsValidation.results_best['auroc']['mean']
                    params_best[cv_outer_split] = parameters
                    clfs_best = deepcopy(clfs)

            if internal_test:
                for clf in clfs_best:
                        ResultsTestInnerCVModels.evaluate_model(clf=clf,
                                                     dataloader=internal_test_loader,
                                                     maximise='auroc')

            if external_test:
                # Now retrain on all the data and test on the outer loop held out test  with the best model
                early_stopping = False
                data_X_train = data_X_outer_trainval.copy()
                data_Y_train = data_Y_outer_trainval.copy()

                data_X_outer_test = data_X_outer_test.copy()
                data_Y_outer_test = data_Y_outer_test.copy()

                ### Process the datasets ###

                scaler = StandardScaler()
                X_train, y_train, scaler = ConverRawt2LSTMinput(timeseries_X=data_X_train,
                                                                timeseries_Y=data_Y_train[
                                                                    data_Y_train['chunk_idx'] == 0],
                                                                targets_column=target_column,
                                                                y_pad=True,
                                                                fillna=True,
                                                                scale=True,
                                                                scaler=scaler,
                                                                scaler_fit=True)

                X_external_test, y_external_test, scaler = ConverRawt2LSTMinput(timeseries_X=data_X_outer_test,
                                                                          timeseries_Y=data_Y_outer_test[
                                                                              data_Y_outer_test['chunk_idx'] == 0],
                                                                          targets_column=target_column,
                                                                          y_pad=True,
                                                                          fillna=True,
                                                                          scale=True,
                                                                          scaler=scaler,
                                                                          scaler_fit=False)

                X_train[X_train == -np.inf] = 0
                X_train[X_train == np.inf] = 0
                X_train[np.isnan(X_train)] = 0

                X_external_test[X_external_test == -np.inf] = 0
                X_external_test[X_external_test == np.inf] = 0
                X_external_test[np.isnan(X_external_test)] = 0

                if debugging:
                    check, correct, errors = check_data_integrity(data_ground_truth=data_X_orig, data_check=X_train,
                                                                  n_checks=1000)
                    if not check:
                        print(f'Training X data, {check}, {correct}, {errors}')

                    check, correct, errors = check_data_integrity(data_ground_truth=data_Y_orig, data_check=y_train,
                                                                  n_checks=1000)

                    if not check:
                        print(f'Training Y data, {check}, {correct}, {errors}')

                    check, correct, errors = check_data_integrity(data_ground_truth=data_X_orig,
                                                                  data_check=X_external_test,
                                                                  n_checks=1000)
                    if not check:
                        print(f'Test X data, {check}, {correct}, {errors}')

                    check, correct, errors = check_data_integrity(data_ground_truth=data_Y_orig,
                                                                  data_check=y_external_test,
                                                                  n_checks=1000)
                    if not check:
                        print(f'Test Y data, {check}, {correct}, {errors}')

                    check_dataset_integrity(data_set_1=X_train, data_set_2=y_train, dataset_type='training_cv')
                    check_dataset_integrity(data_set_1=X_external_test, data_set_2=y_external_test,
                                            dataset_type='test_cv')

                    check_dataset_independence(data_set_1=X_train, data_set_2=X_external_test)
                    check_dataset_independence(data_set_1=y_train, data_set_2=y_external_test)

                train_dataset = SequenceDataset(X_train, y_train)  # dataloader
                train_loader = DataLoader(train_dataset, shuffle=True, batch_size=batch_size)

                external_test_dataset = SequenceDataset(X_external_test, y_external_test)  # dataloader
                external_test_loader = DataLoader(external_test_dataset, shuffle=True, batch_size=batch_size)

                parameters = params_best[cv_outer_split]
                # ResultsTest.update_parameters_outerfolds(parameters=parameters_model, cv=cv_outer_split)

                batch_size = int(parameters['batch_size'][0])
                hidden_size = int(parameters['hidden_size'][0])
                num_layers = int(parameters['num_layers'][0])
                if num_layers > 1:
                    dropout = parameters['dropout'][0]
                else:
                    dropout = 0
                    parameters['dropout'][0] = 0
                lr = parameters['lr'][0]
                n_epochs = int(parameters['n_epochs'][0])

                # Create the LSTM classifier
                clf = LSTMModel(input_size=X_train.shape[-1],
                                hidden_size=hidden_size,
                                output_size=1,
                                num_layers=num_layers,
                                learning_rate=lr,
                                batch_first=True,
                                bidirectional=True,
                                dropout_prob=dropout,
                                device='GPU',
                                seed=self.seed)

                clf.fit(loader_train=train_loader,
                        loader_val=validation_loader,
                        n_epochs=n_epochs,
                        update_freq=1,
                        early_stopping=early_stopping,
                        patience=100,
                        verbose=False,
                        plotting=False)

                ### Record the final number of estimators ###
                parameters['n_epochs_stop'] = [[]]

                ResultsTest.evaluate_model(clf=clf,
                                           dataloader=external_test_loader,
                                           maximise='auroc')

                ResultsTestOCV.evaluate_model(clf=clf,
                                              dataloader=external_test_loader,
                                              maximise='auroc')

                ResultsTestOCV.set_foldername(folder_path=results_path)
                ResultsTestOCV.update_parameters(parameters=parameters)
                ResultsTestOCV.aggregate_results()
                ResultsTestOCV.update_best(results_path, n_cv=1, maximise='auroc', data_type='test', update=True)
                ResultsTestOCV.save_results(path_save=summary_results_path,
                                            filename=f'results_testOCV_{model_type}_{self.seed}.csv')

        if external_test:
            ResultsTest.set_foldername(folder_path=results_path)
            ResultsTest.update_parameters(parameters=parameters)
            ResultsTest.aggregate_results()
            ResultsTest.update_best(results_path, n_cv=n_cv_outer, maximise='auroc', data_type='testExternal',
                                    update=True)
            ResultsTest.save_results(path_save=summary_results_path, filename=f'results_test_{model_type}_{self.seed}.csv')

        if internal_test:
            ResultsTestInnerCVModels.set_foldername(folder_path=results_path)
            ResultsTestInnerCVModels.update_parameters(parameters=parameters)
            ResultsTestInnerCVModels.aggregate_results()
            ResultsTestInnerCVModels.update_best(results_path, n_cv=n_cv_outer, maximise='auroc',
                                                 data_type='testInternal', update=True)
            ResultsTestInnerCVModels.save_results(path_save=summary_results_path,
                                                  filename=f'results_test_innermodel_{model_type}_{self.seed}.csv')

        self.log_experiment_information(chunk_size=chunk_size,
                                        data_type=dataset_type,
                                        experiment_log_path=experiment_log_path,
                                        experiment_name=experiment_name,
                                        hyperparameter_search_type=experiments.search_type,
                                        model_type=model_type,
                                        n_cv_inner=n_cv_inner,
                                        n_cv_outer=n_cv_outer,
                                        n_experiments=experiments.n_experiments,
                                        patient_removed=[drop_patients],
                                        result_metric='AUC',
                                        result_validation=0,
                                        result_test_inner=0,
                                        result_test_outer=0,
                                        seed=self.seed,
                                        stratification_type=stratification,
                                        target_column=target_column)

class NestedCVCluster(NestedCV):

    def __init__(self, seed):
        self.seed = seed

    def run(self,
            data_X,
            data_Y,
            data_demographic,
            clustering_type,
            n_clusters,
            experiments,
            n_cv_outer,
            n_cv_inner,
            target_column,
            imputation,
            model_type,
            los_target,
            dataset_type,
            chunk_size,
            total_data,
            stratification,
            smoothing,
            physiology_cols,
            scaling=False,
            scaling_clustering=True,
            truncate_train=False,
            truncate_hours=24,
            debugging=False,
            drop_patients=[],
            internal_test=False,
            external_test=True):

        # for patient_id in drop_patients:

        data_X = data_X.drop(drop_patients, axis=0, errors='ignore')
        data_Y = data_Y.drop(drop_patients, axis=0, errors='ignore')

        data_X = data_X.sort_index(ascending=True)
        data_Y = data_Y.sort_index(ascending=True)
        
        print(f'n patients = {data_Y.shape[0]}')

        data_X_orig = copy.deepcopy(data_X)
        data_Y_orig = copy.deepcopy(data_Y)

        if stratification == 'balanced':
            outer_splits = self.create_stratified_cvs(data=data_Y,
                                                      target_column=target_column,
                                                      n_cv=n_cv_outer,
                                                      shuffle=True)
        elif stratification == 'random':
            outer_splits = self.create_cvs(data=data_Y,
                                           n_cv=n_cv_outer,
                                           shuffle=True)

        # Create a results object to track the test performance based on the OUTER loop cv models
        ResultsTest = Results(model_type=model_type,
                              parameters={},
                              n_cv=n_cv_outer,
                              los_target=los_target,
                              dataset_type=dataset_type,
                              chunk_size=chunk_size,
                              total_data=total_data)

        # Create a results object to track the test performance based on the INNER loop cv models
        ResultsTestInnerCVModels = Results(model_type=model_type,
                                           parameters={},
                                           n_cv=n_cv_outer,
                                           los_target=los_target,
                                           dataset_type=dataset_type,
                                           chunk_size=chunk_size,
                                           total_data=total_data)

        dataset_name = f'Finalmodelling_earlystopping_{imputation}_stratified_{True}_reduction_nestedCV_imputed_{imputation}'

        experiment_name = f'{model_type}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}'
        summary_results_path = path.join(
            '',
            dataset_name, dataset_type, f'prediction_amount_{chunk_size}', target_column, experiment_name)
        experiment_log_path = path.join(
            '',
            dataset_name, dataset_type, f'prediction_amount_{chunk_size}', target_column)

        # First conduct the outer loop
        for cv_outer_split in tqdm(range(n_cv_outer), desc='Outer loop progress', leave=False, colour='green',
                                   ncols=80):

            data_X_outer_trainval = data_X[data_X.index.isin(outer_splits[cv_outer_split][0])].copy()
            data_Y_outer_trainval = data_Y[data_Y.index.isin(outer_splits[cv_outer_split][0])].copy()
            patient_ids_trainval = list(data_Y_outer_trainval.index)

            data_X_outer_test = data_X[data_X.index.isin(outer_splits[cv_outer_split][1])].copy()
            data_Y_outer_test = data_Y[data_Y.index.isin(outer_splits[cv_outer_split][1])].copy()
            patient_ids_test = list(data_Y_outer_test.index)

            # Create a variable to monitor the best AUC
            AUC_best = 0

            # Keep track of the best model parameters
            model_params_best = {}
            params_best = {}
            experiment_best = 0

            # Create a results object to track the test performance based on the individual OUTER loop cv models, i.e. the
            # average performance of these results should be the same as the result in ResultsTest
            ResultsTestOCV = Results(model_type=model_type,
                                     parameters={},
                                     n_cv=1,
                                     los_target=los_target,
                                     dataset_type=dataset_type,
                                     chunk_size=chunk_size,
                                     total_data=total_data)

            # No for each hyperparameter experiment run the inner loop and collect the results
            for experiment in tqdm(range(experiments.n_experiments), desc='Inner loop progress', leave=False,
                                   colour='green', ncols=80):

                save_folders_created = False
                # These parameters are used for logging purposes
                parameters = experiments.generate_parameters(n=experiment)
                parameters['n_epochs_stop'] = [[]]
                parameters['seed'] = [self.seed]
                parameters["imputed"] = [imputation]
                parameters["OuterCV IDX"] = [cv_outer_split]
                parameters["n_clusters"] = [n_clusters]
                parameters["clustering type"] = clustering_type
                parameters["smoothing"] = smoothing

                # These parameters are used to control the sklearn model
                parameters_model = experiments.generate_parameters_sklearn(n=experiment)
                parameters_model_orig = deepcopy(parameters_model)

                clfs = []

                # Create the results object to track the results of each experiment
                ResultsTrain = Results(model_type=model_type,
                                       parameters=parameters,
                                       n_cv=n_cv_inner,
                                       los_target=los_target,
                                       dataset_type=dataset_type,
                                       chunk_size=chunk_size,
                                       total_data=total_data)

                ResultsValidation = Results(model_type=model_type,
                                            parameters=parameters,
                                            n_cv=n_cv_inner,
                                            los_target=los_target,
                                            dataset_type=dataset_type,
                                            chunk_size=chunk_size,
                                            total_data=total_data)

                ResultsTestCV = Results(model_type=model_type,
                                        parameters=parameters,
                                        n_cv=n_cv_inner,
                                        los_target=los_target,
                                        dataset_type=dataset_type,
                                        chunk_size=chunk_size,
                                        total_data=total_data)

                # print(ResultsValidation.results_best)

                ### Split the CV data into independent train and validation splits
                patient_ids_trainval_cv = deepcopy(patient_ids_trainval)
                if stratification == 'balanced':
                    inner_splits = self.create_stratified_cvs(data=data_Y[data_Y.index.isin(patient_ids_trainval_cv)],
                                                              target_column=target_column,
                                                              n_cv=n_cv_inner,
                                                              shuffle=True)
                elif stratification == 'random':
                    inner_splits = self.create_cvs(data=data_Y[data_Y.index.isin(patient_ids_trainval_cv)],
                                                   n_cv=n_cv_inner,
                                                   shuffle=True)

                # Run the inner loop
                for n in range(n_cv_inner):

                    ### Create the save folders for models and results if this hasn't been done already ###
                    if save_folders_created == False:
                        dataset_name = dataset_name.split('.')[0]
                        results_path = create_results_folder_classification_static(dataset_name=dataset_name,
                                                                                   target=target_column,
                                                                                   chunk_size=chunk_size,
                                                                                   dataset_type=dataset_type,
                                                                                   model_type=experiment_name,
                                                                                   physiology_columns=None)

                        results_path_orig = results_path

                        model_path = create_model_folder_classification_static(dataset_name=dataset_name,
                                                                               target=target_column,
                                                                               chunk_size=chunk_size,
                                                                               dataset_type=dataset_type,
                                                                               model_type=experiment_name,
                                                                               physiology_columns=None)

                        model_path_orig = model_path

                        save_folders_created = True

                    parameters_model = deepcopy(parameters_model_orig)

                    patient_ids_train = inner_splits[n][0]
                    patient_ids_val = inner_splits[n][1]

                    ### Filter the data sets using the relevent patient_ids ###
                    data_X_train = data_X_outer_trainval[data_X_outer_trainval.index.isin(patient_ids_train)]
                    data_X_val = data_X_outer_trainval[data_X_outer_trainval.index.isin(patient_ids_val)]

                    data_Y_train = data_Y_outer_trainval[data_Y_outer_trainval.index.isin(patient_ids_train)]
                    data_Y_val = data_Y_outer_trainval[data_Y_outer_trainval.index.isin(patient_ids_val)]

                    ### Convert the datasets ready for modelling ###

                    model_params = {'n_clusters': n_clusters}
                    if clustering_type == 'knn':
                        ClusteringObj = Clustering(columns=physiology_cols,
                                                   model_params=model_params,
                                                   seed=self.seed)
                    elif clustering_type == 'hmm':
                        ClusteringObj = HMMclustering(columns=physiology_cols,
                                                      model_params=model_params,
                                                      seed=self.seed)

                    data_X_train = ClusteringObj.create_feature_matrix(X=data_X_train,
                                                                       data_demographic=data_demographic,
                                                                       impute=True,
                                                                       scale=scaling_clustering,
                                                                       smoothing=smoothing,
                                                                       truncate_X=truncate_train,
                                                                       truncate_hours=truncate_hours,
                                                                       fit=True)

                    data_X_val = ClusteringObj.create_feature_matrix(X=data_X_val,
                                                                     data_demographic=data_demographic,
                                                                     impute=True,
                                                                     scale=scaling_clustering,
                                                                     smoothing=smoothing,
                                                                     truncate_X=True,
                                                                     truncate_hours=truncate_hours,
                                                                     fit=False)



                    X_train, y_train = convert2static_input(data_X=data_X_train,
                                                            data_y=data_Y_train,
                                                            targets_column=target_column,
                                                            fillna=True,
                                                            drop_index=False)

                    X_validation, y_validation = convert2static_input(data_X=data_X_val,
                                                                      data_y=data_Y_val,
                                                                      targets_column=target_column,
                                                                      fillna=True,
                                                                      drop_index=False)

                    if debugging:
                        check_dataset_integrity(data_set_1=X_train, data_set_2=y_train, dataset_type='training_cv')
                        check_dataset_integrity(data_set_1=X_validation, data_set_2=y_validation,
                                                dataset_type='validation_cv')

                        check_dataset_independence(data_set_1=X_train, data_set_2=X_validation)
                        check_dataset_independence(data_set_1=y_train, data_set_2=y_validation)

                        check, correct, errors = check_data_integrity(data_ground_truth=data_X_orig, data_check=X_train,
                                                                      n_checks=1000)
                        if not check:
                            print(f'Training X data, {check}, {correct}, {errors}')

                        check, correct, errors = check_data_integrity(data_ground_truth=data_Y_orig, data_check=y_train,
                                                                      n_checks=1000)

                        if not check:
                            print(f'Training Y data, {check}, {correct}, {errors}')

                        check, correct, errors = check_data_integrity(data_ground_truth=data_X_orig,
                                                                      data_check=X_validation,
                                                                      n_checks=1000)
                        if not check:
                            print(f'Validation X data, {check}, {correct}, {errors}')

                        check, correct, errors = check_data_integrity(data_ground_truth=data_Y_orig,
                                                                      data_check=y_validation,
                                                                      n_checks=1000)
                        if not check:
                            print(f'Validation Y data, {check}, {correct}, {errors}')

                    if internal_test:
                        data_X_internal_test = data_X[data_X.index.isin(patient_ids_test)].copy()
                        data_Y_internal_test = data_Y[data_Y.index.isin(patient_ids_test)].copy()

                        data_X_internal_test = ClusteringObj.create_feature_matrix(X=data_X_internal_test,
                                                                                   data_demographic=data_demographic,
                                                                                   impute=True,
                                                                                   smoothing=smoothing,
                                                                                   scale=scaling_clustering,
                                                                                   truncate_X=True,
                                                                                   truncate_hours=truncate_hours,
                                                                                   fit=False)

                        X_internal_test, y_internal_test = convert2static_input(data_X=data_X_internal_test,
                                                                                data_y=data_Y_internal_test,
                                                                                targets_column=target_column,
                                                                                fillna=True,
                                                                                drop_index=False)

                    X_train = X_train.replace([np.inf, -np.inf], np.nan)
                    X_validation = X_validation.replace([np.inf, -np.inf], np.nan)

                    if scaling:
                        if model_type != 'XGBoost' or model_type != 'XGBoost_earlystopping':
                            X_train_cols = X_train.columns
                            X_validation_cols = X_validation.columns

                            X_train_idx = X_train.index
                            X_validation_idx = X_validation.index

                            ### Apply feature scalling and fill any missing values with the training mean
                            scaler = StandardScaler()
                            X_train = X_train.fillna(0)
                            X_validation = X_validation.fillna(0)
                            X_train = X_train.fillna(np.nanmean(X_train))
                            X_validation = X_validation.fillna(np.nanmean(X_validation))

                            X_train = scaler.fit_transform(X_train)
                            X_validation = scaler.transform(X_validation)

                            X_train = pd.DataFrame(X_train, columns=X_train_cols, index=X_train_idx)
                            X_validation = pd.DataFrame(X_validation, columns=X_validation_cols, index=X_validation_idx)

                    ### Create the scale position_weight used for class balancing in training ###
                    scale_pos_weight = y_train[y_train == 0].shape[0] / y_train[y_train == 1].shape[0]

                    X_train = X_train.sort_index(ascending=True)
                    y_train = y_train.sort_index(ascending=True)

                    X_validation = X_validation.sort_index(ascending=True)
                    y_validation = y_validation.sort_index(ascending=True)

                    if internal_test:
                        X_internal_test = X_internal_test.replace([np.inf, -np.inf], np.nan)
                        if scaling:
                            if model_type != 'XGBoost' or model_type != 'XGBoost_earlystopping':
                                X_internal_test_cols = X_internal_test.columns
                                X_internal_test_idx = X_internal_test.index
                                ### Apply feature scalling and fill any missing values with the training mean
                                X_internal_test = X_internal_test.fillna(np.nanmean(X_train))
                                X_internal_test = X_internal_test.fillna(0)
                                X_internal_test = scaler.transform(X_internal_test)
                                X_internal_test = pd.DataFrame(X_internal_test, columns=X_internal_test_cols,
                                                               index=X_internal_test_idx)
                            X_internal_test = X_internal_test.sort_index(ascending=True)
                            y_internal_test = y_internal_test.sort_index(ascending=True)

                    if debugging:
                        check_dataset_integrity(data_set_1=X_train, data_set_2=y_train, dataset_type='training_cv')
                        check_dataset_integrity(data_set_1=X_validation, data_set_2=y_validation,
                                                dataset_type='validation_cv')
                        check_dataset_integrity(data_set_1=X_internal_test, data_set_2=y_internal_test,
                                                dataset_type='test_cv')

                    # print(model_type)
                    ### Create the classifier ###
                    if model_type == 'XGBoost':
                        ### Specify the extra XGBoost model parameters needed for training ###
                        parameters_model['scale_pos_weight'] = scale_pos_weight
                        parameters_model['tree_method'] = 'gpu_hist'
                        # parameters_model['eval_metric'] = 'auc'
                        # parameters_model['max_bin'] = 256
                        parameters_model['gpu_id'] = 0
                        parameters_model['random_state'] = self.seed
                        parameters_model['verbosity'] = 0
                        parameters_model['n_estimators'] = experiments.experiments['n_estimators'][experiment]
                        clf = xgb.XGBClassifier(**parameters_model)
                    elif model_type == 'XGBoost_earlystopping':
                        ### Specify the extra XGBoost model parameters needed for training ###
                        parameters_model['scale_pos_weight'] = scale_pos_weight
                        parameters_model['tree_method'] = 'gpu_hist'
                        # parameters_model['eval_metric'] = 'auc'
                        # parameters_model['max_bin'] = 256
                        parameters_model['gpu_id'] = 0
                        parameters_model['random_state'] = self.seed
                        parameters_model['verbosity'] = 0
                        parameters_model['n_estimators'] = experiments.experiments['n_estimators'][experiment]
                        parameters_model['early_stopping_rounds'] = 10
                        clf = xgb.XGBClassifier(**parameters_model)
                    elif model_type == 'logistic_regression':
                        clf = LogisticRegression(**parameters_model)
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
                        clf = KNeighborsClassifier(**parameters_model)
                    elif model_type == 'naive_bayes':
                        clf = GaussianNB(**parameters_model)
                    elif model_type == 'fcnn':
                        device = 'cuda' if torch.cuda.is_available() else 'cpu'
                        parameters_model['input_dim'] = X_train.shape[1]
                        lr = parameters['lr'][0]
                        max_epochs = parameters['max_epochs'][0]

                        del parameters_model['lr']
                        del parameters_model['max_epochs']

                        ClassificationModuleObj = ClassificationModule(**parameters_model)
                        callbacks = []

                        clf = NeuralNetBinaryClassifier(
                            ClassificationModuleObj,
                            criterion=torch.nn.BCEWithLogitsLoss,
                            optimizer=torch.optim.Adam,
                            max_epochs=max_epochs,
                            lr=lr,
                            device=device,
                            callbacks=callbacks,
                            verbose=0
                        )

                    if model_type == 'XGBoost_earlystopping':
                        eval_set = [(X_validation, y_validation)]
                        clf.fit(X_train, y_train, eval_set=eval_set, verbose=False)
                        parameters['n_epochs_stop'][0].append(clf.best_iteration)
                        # parameters_model['early_stopping_rounds'] = 25
                        parameters_model['n_estimators'] = clf.best_iteration
                        del parameters_model['early_stopping_rounds']
                        clf = xgb.XGBClassifier(**parameters_model)
                        clf.fit(X_train, y_train, verbose=True)
                    elif model_type == 'XGBoost':
                        clf.fit(X_train.reset_index(drop=True), y_train.reset_index(drop=True))
                    elif model_type == 'fcnn':
                        clf.fit(X=X_train.astype(np.float32).values,
                                y=y_train.values.ravel().astype(np.float32))
                    else:
                        clf.fit(X=X_train.reset_index(drop=True), y=y_train.values.ravel())

                    #### Save the predictions
                    if model_type == 'fcnn':
                        y_score_train = clf.predict_proba(X=X_train.astype(np.float32).values)
                        y_pred_train = clf.predict(X=X_train.astype(np.float32).values)
                    else:
                        y_score_train = clf.predict_proba(X_train)
                        y_pred_train = clf.predict(X_train)

                    y_pred_train = pd.DataFrame(np.hstack((y_pred_train.reshape((-1, 1)), y_score_train[:, 1].reshape((-1, 1)))), columns=['class', 'class_prob'],
                                                index=y_train.index)

                    if model_type == 'fcnn':
                        y_score_validation = clf.predict_proba(X_validation.astype(np.float32).values)
                        y_pred_validation = clf.predict(X_validation.astype(np.float32).values)
                    else:
                        y_score_validation = clf.predict_proba(X_validation)
                        y_pred_validation = clf.predict(X_validation)
                    y_pred_val = pd.DataFrame(
                        np.hstack((y_pred_validation.reshape((-1, 1)), y_score_validation[:, 1].reshape((-1, 1)))),
                        columns=['class', 'class_prob'],
                        index=y_validation.index)

                    if model_type == 'fcnn':
                        y_score_test = clf.predict_proba(X_internal_test.astype(np.float32).values)
                        y_pred_test = clf.predict(X_internal_test.astype(np.float32).values)
                    else:
                        y_score_test = clf.predict_proba(X_internal_test)
                        y_pred_test = clf.predict(X_internal_test)

                    y_pred_test = pd.DataFrame(
                        np.hstack((y_pred_test.reshape((-1, 1)), y_score_test[:, 1].reshape((-1, 1)))),
                        columns=['class', 'class_prob'],
                        index=y_internal_test.index)

                    y_pred_train.to_csv(path.join(results_path, f'preds_train_{cv_outer_split}_{n}_{self.seed}.csv'))
                    y_pred_val.to_csv(path.join(results_path, f'preds_val_{cv_outer_split}_{n}_{self.seed}.csv'))
                    y_pred_test.to_csv(path.join(results_path, f'preds_test_{cv_outer_split}_{n}_{self.seed}.csv'))

                    ### save the feature importance
                    if model_type == 'XGBoost' or model_type == 'XGBoost_earlystopping':
                        feature_important = clf.get_booster().get_score(importance_type='weight')
                        keys = list(feature_important.keys())
                        values = list(feature_important.values())
                        feature_importance = pd.DataFrame(data=values, index=keys, columns=["score"])

                        feature_importance['score abs'] = feature_importance['score'].abs()
                        feature_importance = feature_importance.sort_values(by="score abs", ascending=False)

                        feature_importance.to_csv(path.join(results_path,
                                                            f'feature_importance_internal_{cv_outer_split}_{n}_{self.seed}.csv'))
                    elif model_type == 'logistic_regression':
                        keys = clf.feature_names_in_
                        values = clf.coef_.T
                        feature_importance = pd.DataFrame(data=values, index=keys, columns=["score"])

                        feature_importance['score abs'] = feature_importance['score'].abs()
                        feature_importance = feature_importance.sort_values(by="score abs", ascending=False)

                        feature_importance.to_csv(path.join(results_path,
                                                            f'feature_importance_internal_{cv_outer_split}_{n}_{self.seed}.csv'))

                    ### Add the classifier to the list of classifiers used in CV ###
                    clfs.append(clf)

                    if model_type == 'fcnn':
                        ResultsTrain.evaluate_model_static(clf=clf,
                                                           data_X=X_train.reset_index(drop=True).astype(np.float32).values,
                                                           data_y=y_train.reset_index(drop=True).astype(np.float32).values)

                        ResultsValidation.evaluate_model_static(clf=clf,
                                                                data_X=X_validation.reset_index(drop=True).astype(np.float32).values,
                                                                data_y=y_validation.reset_index(drop=True).astype(np.float32).values)

                        if internal_test:
                            ResultsTestCV.evaluate_model_static(clf=clf,
                                                                data_X=X_internal_test.reset_index(drop=True).astype(np.float32).values,
                                                                data_y=y_internal_test.reset_index(drop=True).astype(np.float32).values)
                    else:
                        ResultsTrain.evaluate_model_static(clf=clf,
                                                           data_X=X_train,
                                                           data_y=y_train)

                        ResultsValidation.evaluate_model_static(clf=clf,
                                                                data_X=X_validation,
                                                                data_y=y_validation)

                        if internal_test:
                            ResultsTestCV.evaluate_model_static(clf=clf,
                                                                data_X=X_internal_test,
                                                                data_y=y_internal_test)

                ### Process all of the results after CV is completed ###
                ResultsTrain.set_foldername(folder_path=results_path)
                ResultsValidation.set_foldername(folder_path=results_path)

                ResultsTrain.update_parameters(parameters=parameters)
                ResultsValidation.update_parameters(parameters=parameters)

                ResultsTrain.aggregate_results()
                ResultsValidation.aggregate_results()
                ResultsTestCV.aggregate_results()

                update_best = ResultsValidation.check_update_best(maximise='auroc')
                # print(ResultsValidation.results_best)

                ResultsTrain.update_best(results_path, n_cv=n_cv_inner, maximise='auroc', data_type='train',
                                         update=True)
                ResultsValidation.update_best(results_path, n_cv=n_cv_inner, maximise='auroc', data_type='validationCV',
                                              update=True)
                ResultsTestCV.update_best(results_path, n_cv=n_cv_inner, maximise='auroc', data_type='test',
                                          update=True)

                # print(f'ResultsTrain: {len(ResultsTrain.results["auroc"])}')
                # print(f'ResultsValidation: {len(ResultsValidation.results["auroc"])}')

                ResultsTrain.save_results(path_save=summary_results_path,
                                          filename=f'results_train_xgboost_{self.seed}.csv')
                ResultsValidation.save_results(path_save=summary_results_path,
                                               filename=f'results_validationcv_{model_type}_{self.seed}.csv')

                if internal_test:
                    ResultsTestCV.set_foldername(folder_path=results_path)
                    ResultsTestCV.update_parameters(parameters=parameters)
                    ResultsTestCV.aggregate_results()
                    # print(f'ResultsTestCV: {len(ResultsTestCV.results["auroc"])}')
                    ResultsTestCV.update_best(results_path, n_cv=n_cv_inner, maximise='auroc', data_type='testcv',
                                              update=True)

                    ResultsTestCV.save_results(path_save=summary_results_path,
                                               filename=f'results_test_innercv_{model_type}_{self.seed}.csv')

                if ResultsValidation.results_best['auroc']['mean'] > AUC_best:
                    AUC_best = ResultsValidation.results_best['auroc']['mean']
                    model_params_best[cv_outer_split] = parameters_model
                    params_best[cv_outer_split] = parameters
                    clfs_best = deepcopy(clfs)

            if internal_test:
                for clf in clfs_best:
                    if model_type == 'fcnn':
                        ResultsTestInnerCVModels.evaluate_model_static(clf=clf,
                                                                       data_X=X_internal_test.reset_index(drop=True).astype(np.float32).values,
                                                                       data_y=y_internal_test.reset_index(drop=True).astype(np.float32).values)
                    else:
                        ResultsTestInnerCVModels.evaluate_model_static(clf=clf,
                                                                       data_X=X_internal_test,
                                                                       data_y=y_internal_test)

            if external_test:
                # Now retrain on all the data and test on the outer loop held out test  with the best model
                early_stopping = False
                data_X_train = data_X_outer_trainval.copy()
                data_Y_train = data_Y_outer_trainval.copy()

                data_X_outer_test = data_X_outer_test.copy()
                data_Y_outer_test = data_Y_outer_test.copy()

                model_params = {'n_clusters': n_clusters}
                if model_type == 'knn':
                    ClusteringObj = Clustering(columns=physiology_cols,
                                               model_params=model_params,
                                               seed=self.seed)
                elif model_type == 'hmm':
                    ClusteringObj = HMMclustering(columns=physiology_cols,
                                                  model_params=model_params,
                                                  seed=self.seed)

                data_X_train = ClusteringObj.create_feature_matrix(X=data_X_train,
                                                                   data_demographic=data_demographic,
                                                                   impute=True,
                                                                   smoothing=smoothing,
                                                                   scale=scaling_clustering,
                                                                   truncate_X=truncate_train,
                                                                   truncate_hours=truncate_hours,
                                                                   fit=True)

                data_X_outer_test = ClusteringObj.create_feature_matrix(X=data_X_outer_test,
                                                                        data_demographic=data_demographic,
                                                                        impute=True,
                                                                        smoothing=smoothing,
                                                                        scale=scaling_clustering,
                                                                        truncate_X=truncate_train,
                                                                        truncate_hours=truncate_hours,
                                                                        fit=False)

                ### Process the datasets ###
                X_train, y_train = convert2static_input(data_X=data_X_train,
                                                        data_y=data_Y_train,
                                                        targets_column=target_column,
                                                        fillna=True,
                                                        drop_index=False)

                X_external_test, y_external_test = convert2static_input(data_X=data_X_outer_test,
                                                                        data_y=data_Y_outer_test,
                                                                        targets_column=target_column,
                                                                        fillna=True,
                                                                        drop_index=False)

                if debugging:
                    check, correct, errors = check_data_integrity(data_ground_truth=data_X_orig, data_check=X_train,
                                                                  n_checks=1000)
                    if not check:
                        print(f'Training X data, {check}, {correct}, {errors}')

                    check, correct, errors = check_data_integrity(data_ground_truth=data_Y_orig, data_check=y_train,
                                                                  n_checks=1000)

                    if not check:
                        print(f'Training Y data, {check}, {correct}, {errors}')

                    check, correct, errors = check_data_integrity(data_ground_truth=data_X_orig,
                                                                  data_check=X_external_test,
                                                                  n_checks=1000)
                    if not check:
                        print(f'Test X data, {check}, {correct}, {errors}')

                    check, correct, errors = check_data_integrity(data_ground_truth=data_Y_orig,
                                                                  data_check=y_external_test,
                                                                  n_checks=1000)
                    if not check:
                        print(f'Test Y data, {check}, {correct}, {errors}')

                    check_dataset_integrity(data_set_1=X_train, data_set_2=y_train, dataset_type='training_cv')
                    check_dataset_integrity(data_set_1=X_external_test, data_set_2=y_external_test,
                                            dataset_type='test_cv')

                    check_dataset_independence(data_set_1=X_train, data_set_2=X_external_test)
                    check_dataset_independence(data_set_1=y_train, data_set_2=y_external_test)

                X_train = X_train.replace([np.inf, -np.inf], np.nan)
                X_external_test = X_external_test.replace([np.inf, -np.inf], np.nan)
                if model_type != 'XGBoost' or model_type != 'XGBoost_earlystopping':
                    ### Scale and fill any missing data using the training data ###
                    scaler = StandardScaler()

                    X_train = X_train.fillna(np.nanmean(X_train))
                    X_external_test = X_external_test.fillna(np.nanmean(X_external_test))

                    X_train = X_train.fillna(0)
                    X_external_test = X_external_test.fillna(0)

                    X_train_cols = X_train.columns
                    X_external_test_cols = X_external_test.columns

                    X_train_idx = X_train.index
                    X_external_test_idx = X_external_test.index

                    X_train = scaler.fit_transform(X_train)
                    X_external_test = scaler.transform(X_external_test)

                    X_train = pd.DataFrame(X_train, columns=X_train_cols, index=X_train_idx)
                    X_external_test = pd.DataFrame(X_external_test, columns=X_external_test_cols,
                                                   index=X_external_test_idx)

                parameters_model = model_params_best[cv_outer_split]
                parameters = params_best[cv_outer_split]
                ResultsTest.update_parameters_outerfolds(parameters=parameters_model, cv=cv_outer_split)
                ### Define class balance and evaluation set ###
                scale_pos_weight = y_train[y_train == 0].shape[0] / y_train[y_train == 1].shape[0]

                X_train = X_train.sort_index(ascending=True)
                y_train = y_train.sort_index(ascending=True)

                X_external_test = X_external_test.sort_index(ascending=True)
                y_external_test = y_external_test.sort_index(ascending=True)

                if debugging:
                    check_dataset_integrity(data_set_1=X_train, data_set_2=y_train, dataset_type='train_cv')
                    check_dataset_integrity(data_set_1=X_external_test, data_set_2=y_external_test,
                                            dataset_type='test_cv')

                # ### Create and train the classifier ###
                # clf = xgb.XGBClassifier(**parameters_model)
                #
                # clf.fit(X_train, y_train, verbose=True)

                ### Create the classifier ###
                if model_type == 'XGBoost':
                    ### Specify the extra XGBoost model parameters needed for training ###
                    parameters_model['scale_pos_weight'] = scale_pos_weight
                    print(parameters_model)
                    clf = xgb.XGBClassifier(**parameters_model)
                elif model_type == 'XGBoost_earlystopping':
                    ### Specify the extra XGBoost model parameters needed for training ###
                    parameters_model['scale_pos_weight'] = scale_pos_weight
                    clf = xgb.XGBClassifier(**parameters_model)
                elif model_type == 'logistic_regression':
                    clf = LogisticRegression(**parameters_model)
                elif model_type == 'gaussian_process':
                    clf = GaussianProcessClassifier(**parameters_model)
                elif model_type == 'svm':
                    clf_svm = SVC(**parameters_model)
                    clf = CalibratedClassifierCV(clf_svm)
                elif model_type == 'knn':
                    clf = KNeighborsClassifier(**parameters_model)
                elif model_type == 'naive_bayes':
                    clf = GaussianNB(**parameters_model)
                elif model_type == 'fcnn':
                    device = 'cuda' if torch.cuda.is_available() else 'cpu'
                    parameters_model['input_dim'] = X_train.shape[1]
                    lr = parameters['lr'][0]
                    max_epochs = parameters['max_epochs'][0]

                    # del parameters_model['lr']
                    # del parameters_model['max_epochs']
                    ClassificationModuleObj = ClassificationModule(**parameters_model)
                    callbacks = []

                    clf = NeuralNetBinaryClassifier(
                        ClassificationModuleObj,
                        criterion=torch.nn.BCEWithLogitsLoss,
                        optimizer=torch.optim.Adam,
                        max_epochs=max_epochs,
                        lr=lr,
                        device=device,
                        callbacks=callbacks,
                        verbose=0
                    )

                ### Train the model with/without early stopping ###
                if model_type == 'XGBoost_earlystopping':
                    eval_set = [(X_validation, y_validation)]
                    clf.fit(X_train, y_train, eval_set=eval_set, verbose=False)
                    parameters['n_epochs_stop'][0].append(clf.best_iteration)
                    # parameters_model['early_stopping_rounds'] = 25
                    parameters_model['n_estimators'] = clf.best_iteration
                    del parameters_model['early_stopping_rounds']
                    clf = xgb.XGBClassifier(**parameters_model)
                    clf.fit(X_train, y_train, verbose=True)
                elif model_type == 'XGBoost':
                    clf.fit(X_train.reset_index(drop=True), y_train.reset_index(drop=True))
                elif model_type == 'fcnn':
                    clf.fit(X_train.reset_index(drop=True).astype(np.float32).values,
                            y_train.values.ravel().astype(np.float32))
                else:
                    clf.fit(X_train.reset_index(drop=True), y_train.values.ravel())

                if model_type == 'fcnn':
                    y_score_train = clf.predict_proba(X_train.astype(np.float32).values)
                    y_pred_train = clf.predict(X_train.astype(np.float32).values)
                else:
                    y_score_train = clf.predict_proba(X_train)
                    y_pred_train = clf.predict(X_train)

                y_pred_train = pd.DataFrame(
                    np.hstack((y_pred_train.reshape((-1, 1)), y_score_train[:, 1].reshape((-1, 1)))),
                    columns=['class', 'class_prob'],
                    index=y_train.index)

                if model_type == 'fcnn':
                    y_score_test = clf.predict_proba(X_external_test.astype(np.float32).values)
                    y_pred_test = clf.predict(X_external_test.astype(np.float32).values)
                else:
                    y_score_test = clf.predict_proba(X_external_test)
                    y_pred_test = clf.predict(X_external_test)
                y_pred_test = pd.DataFrame(
                    np.hstack((y_pred_test.reshape((-1, 1)), y_score_test[:, 1].reshape((-1, 1)))),
                    columns=['class', 'class_prob'],
                    index=y_external_test.index)

                y_pred_train.to_csv(path.join(results_path, f'preds_trainval_external_{cv_outer_split}_{n}_{self.seed}.csv'))
                y_pred_test.to_csv(path.join(results_path, f'preds_test_external_{cv_outer_split}_{n}_{self.seed}.csv'))

                ### save the feature importance
                if model_type == 'XGBoost' or model_type == 'XGBoost_earlystopping':
                    feature_important = clf.get_booster().get_score(importance_type='weight')
                    keys = list(feature_important.keys())
                    values = list(feature_important.values())
                    feature_importance = pd.DataFrame(data=values, index=keys, columns=["score"])

                    feature_importance['score abs'] = feature_importance['score'].abs()
                    feature_importance = feature_importance.sort_values(by="score abs", ascending=False)

                    feature_importance.to_csv(
                        path.join(results_path, f'feature_importance_external_{cv_outer_split}_{self.seed}.csv'))
                elif model_type == 'logistic_regression':
                    keys = clf.feature_names_in_
                    values = clf.coef_.T
                    feature_importance = pd.DataFrame(data=values, index=keys, columns=["score"])

                    feature_importance['score abs'] = feature_importance['score'].abs()
                    feature_importance = feature_importance.sort_values(by="score abs", ascending=False)

                    feature_importance.to_csv(
                        path.join(results_path, f'feature_importance_external_{cv_outer_split}_{self.seed}.csv'))

                ### Record the final number of estimators ###
                parameters['n_epochs_stop'] = [[]]

                if model_type == 'fcnn':
                    ResultsTest.evaluate_model_static(clf=clf, data_X=X_external_test.astype(np.float32).values, data_y=y_external_test.astype(np.float32))
                    ResultsTestOCV.evaluate_model_static(clf=clf, data_X=X_external_test.astype(np.float32).values, data_y=y_external_test.astype(np.float32))
                else:
                    ResultsTest.evaluate_model_static(clf=clf, data_X=X_external_test,
                                                      data_y=y_external_test)
                    ResultsTestOCV.evaluate_model_static(clf=clf, data_X=X_external_test,
                                                         data_y=y_external_test)

                ResultsTestOCV.set_foldername(folder_path=results_path)
                ResultsTestOCV.update_parameters(parameters=parameters)
                ResultsTestOCV.aggregate_results()
                # print(f'ResultsTestOCV: {len(ResultsTestOCV.results["auroc"])}')
                ResultsTestOCV.update_best(results_path, n_cv=1, maximise='auroc', data_type='test', update=True)
                ResultsTestOCV.save_results(path_save=summary_results_path,
                                            filename=f'results_testOCV_{model_type}_{self.seed}.csv')

        if external_test:
            ResultsTest.set_foldername(folder_path=results_path)
            ResultsTest.update_parameters(parameters=parameters)
            ResultsTest.aggregate_results()
            # print(f'ResultsTest: {len(ResultsTest.results["auroc"])}')
            ResultsTest.update_best(results_path, n_cv=n_cv_outer, maximise='auroc', data_type='testExternal',
                                    update=True)
            ResultsTest.save_results(path_save=summary_results_path, filename=f'results_test_{model_type}_{self.seed}.csv')

        if internal_test:
            ResultsTestInnerCVModels.set_foldername(folder_path=results_path)
            ResultsTestInnerCVModels.update_parameters(parameters=parameters)
            ResultsTestInnerCVModels.aggregate_results()
            # print(f'ResultsTestInnerCVModels: {len(ResultsTestInnerCVModels.results["auroc"])}')
            ResultsTestInnerCVModels.update_best(results_path, n_cv=n_cv_outer, maximise='auroc',
                                                 data_type='testInternal', update=True)
            ResultsTestInnerCVModels.save_results(path_save=summary_results_path,
                                                  filename=f'results_test_innermodel_{model_type}_{self.seed}.csv')

        self.log_experiment_information(chunk_size=chunk_size,
                                        data_type=dataset_type,
                                        experiment_log_path=experiment_log_path,
                                        experiment_name=experiment_name,
                                        hyperparameter_search_type=experiments.search_type,
                                        model_type=model_type,
                                        n_cv_inner=n_cv_inner,
                                        n_cv_outer=n_cv_outer,
                                        n_experiments=experiments.n_experiments,
                                        patient_removed=[drop_patients],
                                        result_metric='AUC',
                                        result_validation=0,
                                        result_test_inner=0,
                                        result_test_outer=0,
                                        seed=self.seed,
                                        stratification_type=stratification,
                                        target_column=target_column)

class NestedCVHierarchical(NestedCV):

    def __init__(self, seed):
        self.seed = seed

    def run(self,
            data_X,
            data_Y,
            n_experiments,
            n_cv_outer,
            n_cv_inner,
            target_column,
            imputation,
            model_type,
            los_target,
            dataset_type,
            chunk_size,
            total_data,
            stratification,
            debugging=False,
            scaling=True,
            drop_patients=[],
            internal_test=False,
            external_test=True):

        # for patient_id in drop_patients:

        data_X = data_X.drop(drop_patients, axis=0, errors='ignore')
        data_Y = data_Y.drop(drop_patients, axis=0, errors='ignore')

        data_X = data_X.sort_index(ascending=True)
        data_Y = data_Y.sort_index(ascending=True)

        data_X_orig = copy.deepcopy(data_X)
        data_Y_orig = copy.deepcopy(data_Y)

        if stratification == 'balanced':
            outer_splits = self.create_stratified_cvs(data=data_Y,
                                                      target_column=target_column,
                                                      n_cv=n_cv_outer,
                                                      shuffle=True)
        elif stratification == 'random':
            outer_splits = self.create_cvs(data=data_Y,
                                           n_cv=n_cv_outer,
                                           shuffle=True)

        # Create a results object to track the test performance based on the OUTER loop cv models
        ResultsTest = Results(model_type=model_type,
                              parameters={},
                              n_cv=n_cv_outer,
                              los_target=los_target,
                              dataset_type=dataset_type,
                              chunk_size=chunk_size,
                              total_data=total_data)

        # Create a results object to track the test performance based on the INNER loop cv models
        ResultsTestInnerCVModels = Results(model_type=model_type,
                                           parameters={},
                                           n_cv=n_cv_outer,
                                           los_target=los_target,
                                           dataset_type=dataset_type,
                                           chunk_size=chunk_size,
                                           total_data=total_data,
                                           debugging=False)

        dataset_name = f'Finalmodelling_earlystopping_{imputation}_stratified_{True}_reduction_nestedCV_imputed_{imputation}'

        experiment_name = f'{model_type}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}'
        summary_results_path = path.join(
            '',
            dataset_name, dataset_type, f'prediction_amount_{chunk_size}', target_column, experiment_name)
        experiment_log_path = path.join(
            '',
            dataset_name, dataset_type, f'prediction_amount_{chunk_size}', target_column)

        # First conduct the outer loop
        for cv_outer_split in tqdm(range(n_cv_outer), desc='Outer loop progress', leave=False, colour='green',
                                   ncols=80):

            data_X_outer_trainval = data_X[data_X.index.isin(outer_splits[cv_outer_split][0])].copy()
            data_Y_outer_trainval = data_Y[data_Y.index.isin(outer_splits[cv_outer_split][0])].copy()
            patient_ids_trainval = list(data_Y_outer_trainval.index)

            data_X_outer_test = data_X[data_X.index.isin(outer_splits[cv_outer_split][1])].copy()
            data_Y_outer_test = data_Y[data_Y.index.isin(outer_splits[cv_outer_split][1])].copy()
            patient_ids_test = list(data_Y_outer_test.index)

            # Create a variable to monitor the best AUC
            AUC_best = 0

            # Keep track of the best model parameters
            model_params_best = {}
            params_best = {}
            experiment_best = 0

            # Create a results object to track the test performance based on the individual OUTER loop cv models, i.e. the
            # average performance of these results should be the same as the result in ResultsTest
            ResultsTestOCV = Results(model_type=model_type,
                                     parameters={},
                                     n_cv=1,
                                     los_target=los_target,
                                     dataset_type=dataset_type,
                                     chunk_size=chunk_size,
                                     total_data=total_data)

            save_folders_created = False

            clfs = []
            parameters = {}

            # Create the results object to track the results of each experiment
            ResultsTrain = Results(model_type=model_type,
                                   parameters=parameters,
                                   n_cv=n_cv_inner,
                                   los_target=los_target,
                                   dataset_type=dataset_type,
                                   chunk_size=chunk_size,
                                   total_data=total_data)

            ResultsValidation = Results(model_type=model_type,
                                        parameters=parameters,
                                        n_cv=n_cv_inner,
                                        los_target=los_target,
                                        dataset_type=dataset_type,
                                        chunk_size=chunk_size,
                                        total_data=total_data,
                                        debugging=False)

            ResultsTestCV = Results(model_type=model_type,
                                    parameters=parameters,
                                    n_cv=n_cv_inner,
                                    los_target=los_target,
                                    dataset_type=dataset_type,
                                    chunk_size=chunk_size,
                                    total_data=total_data)

            # print(ResultsValidation.results_best)

            ### Split the CV data into independent train and validation splits
            patient_ids_trainval_cv = deepcopy(patient_ids_trainval)
            if stratification == 'balanced':
                inner_splits = self.create_stratified_cvs(data=data_Y[data_Y.index.isin(patient_ids_trainval_cv)],
                                                          target_column=target_column,
                                                          n_cv=n_cv_inner,
                                                          shuffle=True)
            elif stratification == 'random':
                inner_splits = self.create_cvs(data=data_Y[data_Y.index.isin(patient_ids_trainval_cv)],
                                               n_cv=n_cv_inner,
                                               shuffle=True)

            X_train_list = []
            X_validation_list = []
            X_internal_test_list = []
            y_train_list = []
            y_validation_list = []
            y_internal_test_list = []
            # Run the inner loop
            for n in range(n_cv_inner):

                ### Create the save folders for models and results if this hasn't been done already ###
                if save_folders_created == False:
                    dataset_name = dataset_name.split('.')[0]
                    results_path = create_results_folder_classification_static(dataset_name=dataset_name,
                                                                               target=target_column,
                                                                               chunk_size=chunk_size,
                                                                               dataset_type=dataset_type,
                                                                               model_type=experiment_name,
                                                                               physiology_columns=None)

                    results_path_orig = results_path

                    model_path = create_model_folder_classification_static(dataset_name=dataset_name,
                                                                           target=target_column,
                                                                           chunk_size=chunk_size,
                                                                           dataset_type=dataset_type,
                                                                           model_type=experiment_name,
                                                                           physiology_columns=None)

                    model_path_orig = model_path

                    save_folders_created = True

                # parameters_model = deepcopy(parameters_model_orig)

                patient_ids_train = inner_splits[n][0]
                patient_ids_val = inner_splits[n][1]

                ### Filter the data sets using the relevent patient_ids ###
                data_X_train = data_X_outer_trainval[data_X_outer_trainval.index.isin(patient_ids_train)]
                data_X_val = data_X_outer_trainval[data_X_outer_trainval.index.isin(patient_ids_val)]

                data_Y_train = data_Y_outer_trainval[data_Y_outer_trainval.index.isin(patient_ids_train)]
                data_Y_val = data_Y_outer_trainval[data_Y_outer_trainval.index.isin(patient_ids_val)]

                ### Convert the datasets ready for modelling ###
                X_train, y_train = convert2static_input(data_X=data_X_train,
                                                        data_y=data_Y_train,
                                                        targets_column=target_column,
                                                        fillna=True,
                                                        drop_index=False)

                X_validation, y_validation = convert2static_input(data_X=data_X_val,
                                                                  data_y=data_Y_val,
                                                                  targets_column=target_column,
                                                                  fillna=True,
                                                                  drop_index=False)

                if debugging:
                    check_dataset_integrity(data_set_1=X_train, data_set_2=y_train, dataset_type='training_cv')
                    check_dataset_integrity(data_set_1=X_validation, data_set_2=y_validation,
                                            dataset_type='validation_cv')

                    check_dataset_independence(data_set_1=X_train, data_set_2=X_validation)
                    check_dataset_independence(data_set_1=y_train, data_set_2=y_validation)

                    check, correct, errors = check_data_integrity(data_ground_truth=data_X_orig, data_check=X_train,
                                                                  n_checks=1000)
                    if not check:
                        print(f'Training X data, {check}, {correct}, {errors}')

                    check, correct, errors = check_data_integrity(data_ground_truth=data_Y_orig, data_check=y_train,
                                                                  n_checks=1000)

                    if not check:
                        print(f'Training Y data, {check}, {correct}, {errors}')

                    check, correct, errors = check_data_integrity(data_ground_truth=data_X_orig,
                                                                  data_check=X_validation,
                                                                  n_checks=1000)
                    if not check:
                        print(f'Validation X data, {check}, {correct}, {errors}')

                    check, correct, errors = check_data_integrity(data_ground_truth=data_Y_orig,
                                                                  data_check=y_validation,
                                                                  n_checks=1000)
                    if not check:
                        print(f'Validation Y data, {check}, {correct}, {errors}')

                if internal_test:
                    data_X_internal_test = data_X[data_X.index.isin(patient_ids_test)].copy()
                    data_Y_internal_test = data_Y[data_Y.index.isin(patient_ids_test)].copy()

                    X_internal_test, y_internal_test = convert2static_input(data_X=data_X_internal_test,
                                                                            data_y=data_Y_internal_test,
                                                                            targets_column=target_column,
                                                                            fillna=True,
                                                                            drop_index=False)

                X_train = X_train.replace([np.inf, -np.inf], np.nan)
                X_validation = X_validation.replace([np.inf, -np.inf], np.nan)

                if scaling:
                    if model_type != 'XGBoost' or model_type != 'XGBoost_earlystopping':
                        X_train_cols = X_train.columns
                        X_validation_cols = X_validation.columns

                        X_train_idx = X_train.index
                        X_validation_idx = X_validation.index

                        # print('Before:', np.nanstd(X_train[X_train_cols[0]]), np.nanstd(X_validation[X_train_cols[0]]), np.nanstd(X_internal_test[X_train_cols[0]]))

                        ### Apply feature scalling and fill any missing values with the training mean
                        # scaler = StandardScaler()
                        scaler = MinMaxScaler()
                        X_train = X_train.fillna(0)
                        X_validation = X_validation.fillna(0)
                        # X_train = X_train.fillna(np.nanmean(X_train))
                        # X_validation = X_validation.fillna(np.nanmean(X_validation))

                        X_train = scaler.fit_transform(X_train)
                        X_validation = scaler.transform(X_validation)

                        X_train = pd.DataFrame(X_train, columns=X_train_cols, index=X_train_idx)
                        X_validation = pd.DataFrame(X_validation, columns=X_validation_cols, index=X_validation_idx)
                else:
                    X_train = X_train.fillna(0)
                    X_validation = X_validation.fillna(0)
                ### Create the scale position_weight used for class balancing in training ###
                # scale_pos_weight = y_train[y_train == 0].shape[0] / y_train[y_train == 1].shape[0]

                X_train = X_train.sort_index(ascending=True)
                y_train = y_train.sort_index(ascending=True)

                X_validation = X_validation.sort_index(ascending=True)
                y_validation = y_validation.sort_index(ascending=True)

                X_train_list.append(X_train)
                X_validation_list.append(X_validation)

                y_train_list.append(y_train)
                y_validation_list.append(y_validation)

                if internal_test:
                    X_internal_test = X_internal_test.replace([np.inf, -np.inf], np.nan)
                    if scaling:
                        if model_type != 'XGBoost' or model_type != 'XGBoost_earlystopping':
                            X_internal_test_cols = X_internal_test.columns
                            X_internal_test_idx = X_internal_test.index
                            ### Apply feature scalling and fill any missing values with the training mean
                            # X_internal_test = X_internal_test.fillna(np.nanmean(X_train))
                            X_internal_test = X_internal_test.fillna(0)

                            X_internal_test = scaler.transform(X_internal_test)
                            X_internal_test = pd.DataFrame(X_internal_test, columns=X_internal_test_cols,
                                                           index=X_internal_test_idx)

                            # print('After:', np.nanstd(X_train[X_train_cols[0]]), np.nanstd(X_validation[X_train_cols[0]]), np.nanstd(X_internal_test[X_train_cols[0]]))

                    else:
                        X_internal_test = X_internal_test.fillna(0)
                    X_internal_test = X_internal_test.sort_index(ascending=True)
                    y_internal_test = y_internal_test.sort_index(ascending=True)
                    #
                    # X_internal_test.to_csv(f'X_internal_test_{cv_outer_split}_{n}.csv')
                    # y_internal_test.to_csv(f'y_internal_test_{cv_outer_split}_{n}.csv')

                    X_internal_test_list.append(X_internal_test)
                    y_internal_test_list.append(y_internal_test)

            # physiology_cols = ['RR', 'HRT', 'BPs', 'BPd', 'BPm', 'ICPm', 'SaO2', 'T1', 'T2', 'ETCO2', 'CPP']
            # model_types = ['XGBoost', 'svm', 'logistic_regression', 'naive_bayes']

            physiology_cols = ['RR', 'HRT', 'BPs', 'BPd', 'BPm', 'ICPm', 'SaO2', 'T1', 'T2', 'ETCO2', 'CPP']
            model_types = ['knn', 'XGBoost', 'logistic_regression', 'svm', 'naive_bayes']

            clf = HierarchicalModelSimple(model_types=model_types,
                                          physiology_columns=physiology_cols,
                                          n_experiments=5,
                                          n_cv=n_cv_inner,
                                          seed=self.seed
                                          )
            clf.determine_measurement_matrix()

            clf.optimise(X_train_list=X_train_list,
                         y_train_list=y_train_list,
                         X_val_list=X_validation_list,
                         y_val_list=y_validation_list)

            for n in range(n_cv_inner):
                ### Add the classifier to the list of classifiers used in CV ###
                clfs.append(clf)

                ResultsTrain.evaluate_model_static(clf=clf,
                                                   data_X=X_train_list[n],
                                                   data_y=y_train_list[n],
                                                   n_cv=n)

                ResultsValidation.evaluate_model_static(clf=clf,
                                                        data_X=X_validation_list[n],
                                                        data_y=y_validation_list[n],
                                                        n_cv=n)

                if internal_test:
                    ResultsTestCV.evaluate_model_static(clf=clf,
                                                        data_X=X_internal_test_list[n],
                                                        data_y=y_internal_test_list[n],
                                                        n_cv=n)
                    ResultsTestInnerCVModels.evaluate_model_static(clf=clf,
                                                        data_X=X_internal_test_list[n],
                                                        data_y=y_internal_test_list[n],
                                                                   n_cv=n)

            ### Process all of the results after CV is completed ###
            ResultsTrain.set_foldername(folder_path=results_path)
            ResultsValidation.set_foldername(folder_path=results_path)

            ResultsTrain.update_parameters(parameters=parameters)
            ResultsValidation.update_parameters(parameters=parameters)

            ResultsTrain.aggregate_results()
            ResultsValidation.aggregate_results()
            # ResultsTestCV.aggregate_results()

            update_best = ResultsValidation.check_update_best(maximise='auroc')
            # print(ResultsValidation.results_best)

            ResultsTrain.update_best(results_path, n_cv=n_cv_inner, maximise='auroc', data_type='train',
                                     update=True)
            ResultsValidation.update_best(results_path, n_cv=n_cv_inner, maximise='auroc', data_type='validationCV',
                                          update=True)
            # ResultsTestCV.update_best(results_path, n_cv=n_cv_inner, maximise='auroc', data_type='test',
            #                           update=True)


            ResultsTrain.save_results(path_save=summary_results_path,
                                      filename=f'results_train_xgboost_{self.seed}.csv')
            ResultsValidation.save_results(path_save=summary_results_path,
                                           filename=f'results_validationcv_{model_type}_{self.seed}.csv')

            if internal_test:
                ResultsTestCV.set_foldername(folder_path=results_path)
                ResultsTestCV.update_parameters(parameters=parameters)
                ResultsTestCV.aggregate_results()
                # print(f'ResultsTestCV: {len(ResultsTestCV.results["auroc"])}')
                ResultsTestCV.update_best(results_path,
                                          n_cv=n_cv_inner,
                                          maximise='auroc',
                                          data_type='testcv',
                                          update=True)

                ResultsTestCV.save_results(path_save=summary_results_path,
                                           filename=f'results_test_innercv_{model_type}_{self.seed}.csv')

            if ResultsValidation.results_best['auroc']['mean'] > AUC_best:
                AUC_best = ResultsValidation.results_best['auroc']['mean']
                # model_params_best[cv_outer_split] = parameters_model
                # params_best[cv_outer_split] = parameters
                clfs_best = deepcopy(clfs)


            if external_test:
                # Now retrain on all the data and test on the outer loop held out test  with the best model
                early_stopping = False
                data_X_train = data_X_outer_trainval.copy()
                data_Y_train = data_Y_outer_trainval.copy()

                data_X_outer_test = data_X_outer_test.copy()
                data_Y_outer_test = data_Y_outer_test.copy()

                ### Process the datasets ###
                X_train, y_train = convert2static_input(data_X=data_X_train,
                                                        data_y=data_Y_train,
                                                        targets_column=target_column,
                                                        fillna=True,
                                                        drop_index=False)

                X_external_test, y_external_test = convert2static_input(data_X=data_X_outer_test,
                                                                        data_y=data_Y_outer_test,
                                                                        targets_column=target_column,
                                                                        fillna=True,
                                                                        drop_index=False)

                if debugging:
                    check, correct, errors = check_data_integrity(data_ground_truth=data_X_orig, data_check=X_train,
                                                                  n_checks=1000)
                    if not check:
                        print(f'Training X data, {check}, {correct}, {errors}')

                    check, correct, errors = check_data_integrity(data_ground_truth=data_Y_orig, data_check=y_train,
                                                                  n_checks=1000)

                    if not check:
                        print(f'Training Y data, {check}, {correct}, {errors}')

                    check, correct, errors = check_data_integrity(data_ground_truth=data_X_orig,
                                                                  data_check=X_external_test,
                                                                  n_checks=1000)
                    if not check:
                        print(f'Test X data, {check}, {correct}, {errors}')

                    check, correct, errors = check_data_integrity(data_ground_truth=data_Y_orig,
                                                                  data_check=y_external_test,
                                                                  n_checks=1000)
                    if not check:
                        print(f'Test Y data, {check}, {correct}, {errors}')

                    check_dataset_integrity(data_set_1=X_train, data_set_2=y_train, dataset_type='training_cv')
                    check_dataset_integrity(data_set_1=X_external_test, data_set_2=y_external_test,
                                            dataset_type='test_cv')

                    check_dataset_independence(data_set_1=X_train, data_set_2=X_external_test)
                    check_dataset_independence(data_set_1=y_train, data_set_2=y_external_test)

                X_train = X_train.replace([np.inf, -np.inf], np.nan)
                X_external_test = X_external_test.replace([np.inf, -np.inf], np.nan)
                if scaling:
                    if model_type != 'XGBoost' or model_type != 'XGBoost_earlystopping':
                        ### Scale and fill any missing data using the training data ###
                        # scaler = StandardScaler()
                        scaler = MinMaxScaler()

                        # X_train = X_train.fillna(np.nanmean(X_train))
                        # X_external_test = X_external_test.fillna(np.nanmean(X_external_test))
                        print('Before:', np.nanstd(X_train[X_train_cols[0]]), np.nanstd(X_external_test[X_train_cols[0]]))
                        X_train = X_train.fillna(0)
                        X_external_test = X_external_test.fillna(0)

                        X_train_cols = X_train.columns
                        X_external_test_cols = X_external_test.columns

                        X_train_idx = X_train.index
                        X_external_test_idx = X_external_test.index

                        X_train = scaler.fit_transform(X_train)
                        X_external_test = scaler.transform(X_external_test)

                        X_train = pd.DataFrame(X_train, columns=X_train_cols, index=X_train_idx)
                        X_external_test = pd.DataFrame(X_external_test, columns=X_external_test_cols,
                                                       index=X_external_test_idx)

                        print('After:', np.nanstd(X_train[X_train_cols[0]]),
                              np.nanstd(X_external_test[X_train_cols[0]]))
                else:
                    X_train = X_train.fillna(0)
                    X_external_test = X_external_test.fillna(0)

                # parameters_model = model_params_best[cv_outer_split]
                # parameters = params_best[cv_outer_split]

                parameters_model = {}
                parameters = {}
                ResultsTest.update_parameters_outerfolds(parameters=parameters_model, cv=cv_outer_split)
                X_train = X_train.sort_index(ascending=True)
                y_train = y_train.sort_index(ascending=True)

                X_external_test = X_external_test.sort_index(ascending=True)
                y_external_test = y_external_test.sort_index(ascending=True)

                X_train_list = [X_train] * n_cv_inner
                X_validation_list = [X_validation] * n_cv_inner
                X_external_test_list = [X_external_test] * n_cv_inner

                y_train_list = [y_train] * n_cv_inner
                y_validation_list = [y_validation] * n_cv_inner
                y_external_test_list = [y_external_test] * n_cv_inner

                # X_external_test.to_csv(f'X_external_test_{cv_outer_split}.csv')
                # y_external_test.to_csv(f'y_external_test_{cv_outer_split}.csv')

                if debugging:
                    check_dataset_integrity(data_set_1=X_train, data_set_2=y_train, dataset_type='train_cv')
                    check_dataset_integrity(data_set_1=X_external_test, data_set_2=y_external_test,
                                            dataset_type='test_cv')

                # ### Create and train the classifier ###
                # clf = xgb.XGBClassifier(**parameters_model)
                #
                # clf.fit(X_train, y_train, verbose=True)

                ### Record the final number of estimators ###
                parameters['n_epochs_stop'] = [[]]

                for n in range(n_cv_inner):

                    ResultsTest.evaluate_model_static(clf=clf, data_X=X_external_test_list[n],
                                                      data_y=y_external_test_list[n],
                                                      n_cv=n)
                    ResultsTestOCV.evaluate_model_static(clf=clf, data_X=X_external_test_list[n],
                                                         data_y=y_external_test_list[n],
                                                         n_cv=n)

                ResultsTestOCV.set_foldername(folder_path=results_path)
                ResultsTestOCV.update_parameters(parameters=parameters)
                ResultsTestOCV.aggregate_results()
                # print(f'ResultsTestOCV: {len(ResultsTestOCV.results["auroc"])}')
                ResultsTestOCV.update_best(results_path, n_cv=1, maximise='auroc', data_type='test', update=True)
                ResultsTestOCV.save_results(path_save=summary_results_path,
                                            filename=f'results_testOCV_{model_type}_{self.seed}.csv')

        if external_test:
            ResultsTest.set_foldername(folder_path=results_path)
            ResultsTest.update_parameters(parameters=parameters)
            ResultsTest.aggregate_results()
            # print(f'ResultsTest: {len(ResultsTest.results["auroc"])}')
            ResultsTest.update_best(results_path, n_cv=n_cv_outer, maximise='auroc', data_type='testExternal',
                                    update=True)
            ResultsTest.save_results(path_save=summary_results_path, filename=f'results_test_{model_type}_{self.seed}.csv')

        if internal_test:
            ResultsTestInnerCVModels.set_foldername(folder_path=results_path)
            ResultsTestInnerCVModels.update_parameters(parameters=parameters)
            ResultsTestInnerCVModels.aggregate_results()
            # print(f'ResultsTestInnerCVModels: {len(ResultsTestInnerCVModels.results["auroc"])}')
            ResultsTestInnerCVModels.update_best(results_path, n_cv=n_cv_outer*n_cv_inner, maximise='auroc',
                                                 data_type='testInternal', update=True)
            ResultsTestInnerCVModels.save_results(path_save=summary_results_path,
                                                  filename=f'results_test_innermodel_{model_type}_{self.seed}.csv')

        self.log_experiment_information(chunk_size=chunk_size,
                                        data_type=dataset_type,
                                        experiment_log_path=experiment_log_path,
                                        experiment_name=experiment_name,
                                        hyperparameter_search_type=None,
                                        model_type=model_type,
                                        n_cv_inner=n_cv_inner,
                                        n_cv_outer=n_cv_outer,
                                        n_experiments=None,
                                        patient_removed=[drop_patients],
                                        result_metric='AUC',
                                        result_validation=0,
                                        result_test_inner=0,
                                        result_test_outer=0,
                                        seed=self.seed,
                                        stratification_type=stratification,
                                        target_column=target_column)

