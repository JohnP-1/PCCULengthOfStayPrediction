import pandas as pd

def sanity_check_datasets(datasets):

    check_number_of_patients(datasets)

def get_unique_patients(dataset):

    if 'NUMBER' in dataset.columns:
        n_patients = len(dataset['NUMBER'].unique())
    else:
        n_patients = len(dataset.index.unique())

    return n_patients

def check_number_of_patients(datasets):

    return_string = 'Patient Numbers'

    for dataset in datasets.keys():
        try:
            return_string += f', {dataset}={get_unique_patients(datasets[dataset])}'
        except:
            print(f'Can\'t extract patient numbers for {dataset}')

    print(return_string)