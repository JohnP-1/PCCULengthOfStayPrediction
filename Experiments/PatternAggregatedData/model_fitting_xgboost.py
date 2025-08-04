import sys

# adding Folder_2 to the system path
sys.path.insert(0, '')


import pandas as pd
from helper_functions import *
from DataLoader import *
from LSTMModel import *
import torch
from LSTMBasedFunctions import *
from torch.utils.data import DataLoader
import warnings
import seaborn as sns
import pickle
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler
from sklearn.manifold import TSNE
warnings.filterwarnings("error")
pd.options.mode.chained_assignment = None  # default='warn'

seed = 10
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

########################################################################
############################ Parameters ################################
########################################################################

### Parameters ###
model_type = 'XGBoost_testing'
# chunk_size_list = [24, 48, 12]
chunk_size_list = [24]
dataset_types = ['Pattern', 'demographic']
dataset_type = '_'.join(dataset_types + ['aggregated'])
los_cutoff = 1
# los_target = 4
# los_targets = [4, 5, 3]
# los_targets = [4, 5]
los_targets = [4]
# los_targets = [4, 5]
smoothing = False
total_data = 48
n_experiments = 100
early_stopping = False
positive_negative_only = True
# target_column = 'los_static_4day'

n_cv = 5
split_test = 0.2
split_external_val = 0.5
split_train = 1 - (1 / n_cv)
split_val = 1 / n_cv

reduction = None
if reduction is not None:
    n_components = 500
else:
    n_components = 0

physiology_cols = ['RR', 'HRT', 'BPs', 'BPd', 'BPm', 'ICPm', 'SaO2', 'T1', 'T2', 'ETCO2', 'CPP']

patient_drop = True


### evaluation metrics ###
auroc = True
auprc = True
f1 = True
precision = True
recall = True
tpr = True

### Define key paths ###
save_path = f''
demographic_path = ''

### Experiment Creation ###
ExperimentsObj = Experiments(n_experiments=n_experiments,
                             seed=seed)

ExperimentsObj.add_hyperparameter(name='n_estimators',
                                  low=5,
                                  high=250,
                                  values=None,
                                  n_levels=3,
                                  param_type='int')

ExperimentsObj.add_hyperparameter(name='max_depth',
                                  low=1,
                                  high=25,
                                  values=None,
                                  n_levels=3,
                                  param_type='int')

ExperimentsObj.add_hyperparameter(name='learning_rate',
                                  low=-3,
                                  high=0,
                                  values=None,
                                  n_levels=3,
                                  param_type='exp')

ExperimentsObj.add_hyperparameter(name='colsample_bytree',
                                  low=0.7,
                                  high=1,
                                  values=None,
                                  n_levels=3,
                                  param_type='float')

ExperimentsObj.add_hyperparameter(name='subsample',
                                  low=0.7,
                                  high=1,
                                  values=None,
                                  n_levels=3,
                                  param_type='float')

ExperimentsObj.add_hyperparameter(name='reg_lambda',
                                  low=-3,
                                  high=3,
                                  values=None,
                                  n_levels=3,
                                  param_type='exp')

ExperimentsObj.add_hyperparameter(name='mining_frequency',
                                  low=None,
                                  high=None,
                                  values=[0.5, 0.75, 0.9],
                                  n_levels=3,
                                  param_type='values')

ExperimentsObj.add_hyperparameter(name='aggregation_freq',
                                  low=None,
                                  high=None,
                                  values=['30M', '1H', '2H'],
                                  n_levels=3,
                                  param_type='values')

ExperimentsObj.generate_experiments(search_type='random')

### Create the folder save locations

# aggregation_freq = 30
# mining_freq = 0.9

for imputation in [True]:
    dataset_name = f'Finalmodelling_earlystopping_{early_stopping}_stratified_{True}_reduction_{n_components}_externalval_TRUE_imputed_{imputation}'
    # summary_results_path = path.join(
    #     dataset_name, dataset_type, model_type)
    for chunk_size in chunk_size_list:
        for los_target in los_targets:
            target_column = f'los_static_{los_target}day'
            summary_results_path = path.join(
                ',
                dataset_name, dataset_type, f'prediction_amount_{chunk_size}', target_column, model_type)

            # print(summary_results_path)
            for experiment in range(ExperimentsObj.n_experiments):
                print(f'Imputation {imputation}, los_target {los_target}, processing experiment {experiment+1} of {ExperimentsObj.n_experiments} experiments ...')

                save_folders_created = False

                clfs = [] #List for the cross validation models

                # These parameters are used for logging purposes
                parameters = ExperimentsObj.generate_parameters(n=experiment)
                parameters['n_epochs_stop'] = [[]]
                parameters['seed'] = [seed]
                parameters["imputed"] = [imputation]

                # print(parameters)

                # These parameters are used to control the sklearn model
                parameters_model = ExperimentsObj.generate_parameters_sklearn(n=experiment)

                ########################################################################
                #################### Load the Processed Data ###########################
                ########################################################################

                folder_name = f'DATASET_{dataset_types[0].lower()}_TOTALDATA_24hrs_CHUNKSIZE_{chunk_size}hrs_IMPUTED_{parameters["imputed"][0]}_LOSCUTOFF_{los_cutoff}_SMOOTHING_{smoothing}_aggregation_{True}_aggregationfreq_{parameters["aggregation_freq"][0]}_mining_freq_{parameters["mining_frequency"][0]}'

                load_path = path.join(save_path, folder_name)

                data_Y = pd.read_csv(path.join(load_path, 'targets.csv'))
                data_Y = data_Y[data_Y['chunk_idx'] == 0]

                ### Load the Demographic data and process it
                data_demographic = pd.read_csv(path.join(demographic_path, 'Demographics_combined.csv'))
                data_demographic_processed = process_demographic_static(demographic_data=data_demographic,
                                                                        onehot_encode=True)

                ## Join the datasets ###
                data_Y = data_Y.set_index('NUMBER')

                ### Create the logging objects for different sets
                ResultsTrain = Results(model_type=model_type,
                                       parameters=parameters,
                                       n_cv=n_cv,
                                       los_target=los_target,
                                       dataset_type=dataset_type,
                                       chunk_size=chunk_size,
                                       total_data=total_data)

                ResultsValidationCV = Results(model_type=model_type,
                                       parameters=parameters,
                                       n_cv=n_cv,
                                       los_target=los_target,
                                       dataset_type=dataset_type,
                                       chunk_size=chunk_size,
                                       total_data=total_data)

                ResultsValidation = Results(model_type=model_type,
                                            parameters=parameters,
                                            n_cv=n_cv,
                                            los_target=los_target,
                                            dataset_type=dataset_type,
                                            chunk_size=chunk_size,
                                            total_data=total_data)

                ResultsTestCV = Results(model_type=model_type,
                                      parameters=parameters,
                                      n_cv=n_cv,
                                      los_target=los_target,
                                      dataset_type=dataset_type,
                                      chunk_size=chunk_size,
                                      total_data=total_data)

                ResultsTest = Results(model_type=model_type,
                                       parameters=parameters,
                                       n_cv=n_cv,
                                       los_target=los_target,
                                       dataset_type=dataset_type,
                                       chunk_size=chunk_size,
                                       total_data=total_data)


                # Initially load all training data


                early_stopping = False
                ### Start the cross validation ###
                for n in range(n_cv):

                    ### Filter the data sets using the relevent patient_ids ###
                    data_X_train = pd.read_csv(path.join(load_path, f'encodings_train_cv{n}.csv'))
                    data_X_val = pd.read_csv(path.join(load_path, f'encodings_validation_cv{n}.csv'))
                    data_X_test = pd.read_csv(path.join(load_path, f'encodings_test.csv'))

                    if positive_negative_only:
                        columns = ['NUMBER']
                        for column in data_X_train.columns:
                            if 'positive' in column or 'negative' in column:
                                columns.append(column)

                    data_X_train = data_X_train[columns]
                    data_X_val = data_X_val[columns]

                    data_X_train = join_datasets(datasets=[data_X_train, data_demographic_processed], join_on='NUMBER')
                    data_X_val = join_datasets(datasets=[data_X_val, data_demographic_processed], join_on='NUMBER')
                    data_X_testcv = join_datasets(datasets=[data_X_test, data_demographic_processed], join_on='NUMBER')

                    data_Y_train = data_Y[data_Y.index.isin(data_X_train.index.unique())]
                    data_Y_val = data_Y[data_Y.index.isin(data_X_val.index.unique())]
                    data_Y_testcv = data_Y[data_Y.index.isin(data_X_testcv.index.unique())]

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

                    X_train_cols = X_train.columns
                    X_validation_cols = X_validation.columns

                    X_train_idx = X_train.index
                    X_validation_idx = X_validation.index

                    ### Apply feature scalling and fill any missing values with the training mean
                    scaler = StandardScaler()
                    X_train = X_train.fillna(np.nanmean(X_train))
                    X_validation = X_validation.fillna(np.nanmean(X_train))

                    X_train = scaler.fit_transform(X_train)
                    X_validation = scaler.transform(X_validation)

                    X_train = pd.DataFrame(X_train, columns=X_train_cols, index=X_train_idx)
                    X_validation = pd.DataFrame(X_validation, columns=X_validation_cols, index=X_validation_idx)

                    # print(X_train)
                    # print(X_validation)
                    # X_testcv = pd.DataFrame(X_testcv, columns=X_testcv_cols)

                    # print(X_train)
                    # print(y_train)

                    ### Create the scale position_weight used for class balancing in training ###
                    scale_pos_weight = y_train[y_train == 0].shape[0] / y_train[y_train == 1].shape[0]
                    # print(f'cv {n}: {y_train[y_train == 0].shape[0]}, {y_train[y_train == 1].shape[0]}, {scale_pos_weight}')
                    # print(scale_pos_weight)
                    ### Create the eval set which is used for early stopping

                    X_train = X_train.sort_index(ascending=True)
                    y_train = y_train.sort_index(ascending=True)

                    X_validation = X_validation.sort_index(ascending=True)
                    y_validation = y_validation.sort_index(ascending=True)

                    eval_set = [(X_validation, y_validation.values.reshape((-1, 1)))]

                    ### Specify the extra XGBoost model parameters needed for training ###
                    parameters_model['scale_pos_weight'] = scale_pos_weight
                    parameters_model['tree_method'] ='gpu_hist'
                    if early_stopping:
                        parameters_model['early_stopping_rounds'] = 25
                    parameters_model['eval_metric'] = 'auc'
                    parameters_model['max_bin'] = 256
                    parameters_model['gpu_id'] = 0
                    parameters_model['random_state'] = seed
                    parameters_model['verbosity'] = 0

                    ### Create the classifier ###
                    clf = xgb.XGBClassifier(**parameters_model)

                    ### Train the model with/without early stopping ###
                    if early_stopping:
                        clf.fit(X_train, y_train, eval_set=eval_set, verbose=False)
                    else:
                        clf.fit(X_train, y_train, verbose=True)

                    # print(clf.predict_proba(X_validation)[:, 1])
                    # print(y_validation)
                    # print(clf.classes_)

                    # ### Record the number of trees used in training after early stopping ###
                    # parameters['n_epochs_stop'][0].append(clf.best_ntree_limit)

                    ### Add the classifier to the list of classifiers used in CV ###
                    clfs.append(clf)

                    ### Evaluate the model on a variety of test statistics ###
                    # print(f'cv: {n}')
                    # print('train')
                    ResultsTrain.evaluate_model_static(clf=clf,
                                                       data_X=X_train,
                                                       data_y=y_train)

                    # print('val')
                    ResultsValidationCV.evaluate_model_static(clf=clf,
                                                            data_X=X_validation,
                                                            data_y=y_validation)

                    # # print('testcv')
                    # ResultsTestCV.evaluate_model_static(clf=clf,
                    #                                         data_X=X_testcv,
                    #                                         data_y=y_testcv)

                    ### Create the save folders for models and results if this hasn't been done already ###
                    if save_folders_created == False:
                        dataset_name = dataset_name.split('.')[0]
                        results_path = create_results_folder_classification_static(dataset_name=dataset_name,
                                                                                   target=target_column,
                                                                                   chunk_size=chunk_size,
                                                                                   dataset_type=dataset_type,
                                                                                   model_type=model_type,
                                                                                   physiology_columns=None)

                        results_path_orig = results_path

                        model_path = create_model_folder_classification_static(dataset_name=dataset_name,
                                                                               target=target_column,
                                                                               chunk_size=chunk_size,
                                                                               dataset_type=dataset_type,
                                                                               model_type=model_type,
                                                                               physiology_columns=None)

                        model_path_orig = model_path

                        model_path_temp = create_model_folder_classification_static_temp(dataset_name=dataset_name,
                                                                                         target=target_column,
                                                                                         chunk_size=chunk_size,
                                                                                         dataset_type=dataset_type,
                                                                                         model_type=model_type,
                                                                                         physiology_columns=None)

                        save_folders_created = True


                ### Process all of the results after CV is completed ###
                ResultsTrain.set_foldername(folder_path=results_path)
                ResultsValidationCV.set_foldername(folder_path=results_path)

                ResultsTrain.update_parameters(parameters=parameters)
                ResultsValidationCV.update_parameters(parameters=parameters)

                ResultsTrain.aggregate_results()
                ResultsValidationCV.aggregate_results()

                update_best = ResultsValidationCV.check_update_best(maximise='auroc')
                #
                ResultsTrain.update_best(results_path, n_cv=n_cv, maximise='auroc', data_type='train', update=True)
                ResultsValidationCV.update_best(results_path, n_cv=n_cv, maximise='auroc', data_type='validationCV', update=True)

                ResultsTrain.save_results(path_save=summary_results_path, filename='results_train_xgboost.csv')
                ResultsValidationCV.save_results(path_save=summary_results_path, filename='results_validationcv_xgboost.csv')

                ### Next the External test data is evaluated, first the model is retrained on all of the CV data and validated
                ### on the external validation set before being tested on the external test set. ###
                ### Split the datasets into train/external validation/external test ###
                data_X_train = pd.read_csv(path.join(load_path, f'encodings_trainval.csv'))
                data_X_test = pd.read_csv(path.join(load_path, f'encodings_test.csv'))

                if positive_negative_only:
                    columns = ['NUMBER']
                    for column in data_X_train.columns:
                        if 'positive' in column or 'negative' in column:
                            columns.append(column)

                data_X_train = data_X_train[columns]
                data_X_test = data_X_test[columns]

                data_X_train = join_datasets(datasets=[data_X_train, data_demographic_processed], join_on='NUMBER')
                data_X_external_test = join_datasets(datasets=[data_X_test, data_demographic_processed], join_on='NUMBER')

                data_Y_train = data_Y[data_Y.index.isin(data_X_train.index.unique())]
                data_Y_external_test = data_Y[data_Y.index.isin(data_X_external_test.index.unique())]

                ### Process the datasets ###
                X_train, y_train = convert2static_input(data_X=data_X_train,
                                                        data_y=data_Y_train,
                                                        targets_column=target_column,
                                                        fillna=True,
                                                        drop_index=False)

                #
                X_external_test, y_external_test = convert2static_input(data_X=data_X_external_test,
                                                                        data_y=data_Y_external_test,
                                                                        targets_column=target_column,
                                                                        fillna=True,
                                                                        drop_index=False)

                # X_external_test.to_csv('X_external_test.csv')
                # pd.DataFrame(y_external_test, columns=[target_column], index=X_external_test.index).to_csv('Y_external_test.csv')

                y_external_test = pd.DataFrame(y_external_test, columns=[target_column], index=X_external_test.index)

                ### Scale and fill any missing data using the training data ###
                scaler = StandardScaler()

                X_train = X_train.fillna(np.nanmean(X_train))
                X_external_test = X_external_test.fillna(np.nanmean(X_train))

                X_train = X_train.fillna(0)
                X_external_test = X_external_test.fillna(0)

                X_train_cols = X_train.columns
                X_external_test_cols = X_external_test.columns

                X_train_idx = X_train.index
                X_external_test_idx = X_external_test.index

                X_train = scaler.fit_transform(X_train)
                # X_external_val = scaler.transform(X_external_val)
                # X_external_test = scaler.transform(X_external_test)
                X_external_test = scaler.transform(X_external_test)

                X_train = pd.DataFrame(X_train, columns=X_train_cols, index=X_train_idx)
                X_external_test = pd.DataFrame(X_external_test, columns=X_external_test_cols, index=X_external_test_idx)

                # ### Apply dimensionality reduction if specified ###
                # if reduction is not None:
                #     Reducer = DimensionalityReduction(technique=reduction)
                #     X_train = Reducer.fit_transform(X_train, n_components=n_components, random_state=seed)
                #     X_external_val = Reducer.transform(X_external_val)
                #     X_external_test = Reducer.transform(X_external_test)

                ### Define class balance and evaluation set ###
                scale_pos_weight = y_train[y_train == 0].shape[0] / y_train[y_train == 1].shape[0]
                # print(f'Test: {scale_pos_weight}')
                # scale_pos_weight = 1
                parameters_model['scale_pos_weight'] = scale_pos_weight

                # print(y_train.shape[0], y_train[y_train == 1].shape[0]/ y_train.shape[0], y_external_val.shape[0], y_external_val[y_external_val == 1].shape[0]/ y_external_val.shape[0], y_external_test.shape[0],y_external_test[y_external_test == 1].shape[0]/ y_external_test.shape[0])

                X_train = X_train.sort_index(ascending=True)
                y_train = y_train.sort_index(ascending=True)

                X_external_test = X_external_test.sort_index(ascending=True)
                y_external_test = y_external_test.sort_index(ascending=True)

                if early_stopping:
                    parameters_model['early_stopping_rounds'] = 100

                ### Create and train the classifier ###
                clf = xgb.XGBClassifier(**parameters_model)
                if early_stopping:
                    clf.fit(X_train, y_train, eval_set=eval_set, verbose=False)
                else:
                    clf.fit(X_train, y_train, verbose=True)

                y_preds = clf.predict(X_external_test)
                y_preds_prob = clf.predict_proba(X_external_test)[:, 1]
                # print()
                # print(y_external_test)

                # y_final = pd.concat([y_external_test, pd.DataFrame(y_preds, columns=['Pred'], index=y_external_test.index), pd.DataFrame(y_preds_prob, columns=['Prob'], index=y_external_test.index)], axis=1)
                # print(roc_auc_score(y_external_test, y_preds_prob))
                # print(y_final)

                # print(clf.classes_)

                ### Record the final number of estimators ###
                parameters['n_epochs_stop'] = [[]]
                # parameters['n_epochs_stop'][0].append(clf.best_ntree_limit)
                # parameters_model['n_estimators'] = parameters['n_epochs_stop'][0][0]
                #
                # ### No longer any need to use early stopping ###
                # if early_stopping:
                #     del parameters_model['early_stopping_rounds']
                #
                # ### Create the final training data ###
                # X_train_val = np.vstack((X_train, X_external_val))
                # y_train_val = np.vstack((y_train, y_external_val))
                #
                # ### Fit the final model and evaluate it ###
                # clf = xgb.XGBClassifier(**parameters_model)
                # clf.fit(X_train_val, y_train_val)
                # ResultsValidation.evaluate_model_static(clf=clf, data_X=X_external_val, data_y=y_external_val)
                # print('test')
                ResultsTest.evaluate_model_static(clf=clf, data_X=X_external_test, data_y=y_external_test)

                # ResultsValidation.set_foldername(folder_path=results_path)
                # ResultsValidation.update_parameters(parameters=parameters)
                # ResultsValidation.aggregate_results()
                # ResultsValidation.update_best(results_path, n_cv=1, maximise='auroc', data_type='validation', update=True)
                # ResultsValidation.save_results(path_save=summary_results_path, filename='results_validation_xgboost.csv')

                ResultsTest.set_foldername(folder_path=results_path)
                ResultsTest.update_parameters(parameters=parameters)
                ResultsTest.aggregate_results()
                ResultsTest.update_best(results_path, n_cv=1, maximise='auroc', data_type='test', update=True)
                ResultsTest.save_results(path_save=summary_results_path, filename='results_test_xgboost.csv')
                # ResultsTest.save_model(clfs=[clf],
                #                              models_folder=model_path_orig,
                #                              results_path=summary_results_path,
                #                              fitting_type='test',
                #                              results_filename='results_validation_xgboost.csv',
                #                              model_type=model_type,
                #                              dataset_type=dataset_type,
                #                              option='current')
