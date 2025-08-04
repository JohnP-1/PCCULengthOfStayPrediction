import pandas as pd
import numpy as np
from helper_functions import *
from sequence_functions import *
from time import time


import pandas as pd
import numpy as np
from helper_functions import *
from sequence_functions import *
from time import time


class PatternMiner:

    def __init__(self, sequence_preprocessor):

        self.sequence_preprocessor = sequence_preprocessor

    def update_limits(self, limits):

        self.limits = limits
        self.limits = sorted(self.limits)
        self.update_labels()

    def update_labels(self):

        if np.nan not in self.limits2labels.keys():
            self.limits2labels[np.nan] = self.counter_labels
            self.labels2limits[self.counter_labels] = np.nan
            self.counter_labels += 1

        for limit in self.limits:
            if limit not in self.limits2labels.keys():
                self.limits2labels[limit] = self.counter_labels
                self.labels2limits[self.counter_labels] = limit
                self.counter_labels += 1

    def mine_dichotomic_patterns(self,
                                 sequence_df,
                                 column,
                                 min_frequency_pos,
                                 min_frequency_neg,
                                 max_span,
                                 batch_size=10000,
                                 n_jobs=2,
                                 verbose=True):

        args = {}
        args['min_frequency_pos'] = min_frequency_pos
        args['min_frequency_neg'] = min_frequency_neg
        args['max_span'] = max_span
        args['batch_size'] = batch_size
        args['n_jobs'] = n_jobs

        sequence_df = sequence_df[sequence_df['Measurement']==column]

        # Input lists
        sequences = sequence_df['event_sequence'].values.tolist()

        # Get sequences having positive labels, and associated attributes.
        sequences_pos = sequence_df[sequence_df['label']==1]['event_sequence'].values.tolist()
        seq2pat_pos = Seq2Pat(sequences_pos, batch_size=batch_size, n_jobs=n_jobs)

        # Get sequences having positive labels, and associated attributes.
        sequences_neg = sequence_df[sequence_df['label']==0]['event_sequence'].values.tolist()
        seq2pat_neg = Seq2Pat(sequences_neg, batch_size=batch_size, n_jobs=n_jobs)

        t = time()

        # Run DPM on positive and negative patterns and return a dict of pattern aggregations
        aggregation_to_patterns = dichotomic_pattern_mining(seq2pat_pos, seq2pat_neg,
                                                            args['min_frequency_pos'],
                                                            args['min_frequency_neg'])

        if verbose:
            print(f'DPM finished for column {column}! Runtime: {time()-t:.4f} sec')
            for aggregation, patterns in aggregation_to_patterns.items():
                print("Aggregation: ", aggregation, " with number of patterns: ", len(patterns))
            print('\n')

        return aggregation_to_patterns

    def filter_results(self, results, min_length=1, max_length=120, remove_nan=False):

        filtered_results = []

        for item in results:
            if len(item) >= min_length and len(item) <= max_length:
                if not remove_nan:
                    filtered_results.append(item)
                else:
                    if self.limits2labels[np.nan] not in item:
                        filtered_results.append(item)

        return filtered_results

    def get_features(self,
                     sequences,
                     patterns,
                     max_span,
                     aggregations,
                     column):

        encodings_list = []
        for aggregation in aggregations:
            # find one hot encoding of each sequence for each pattern subject to constraints
            pat2feat = Pat2Feat()

            data_measurement = sequences[sequences['Measurement'] == column].copy()
            encodings = pat2feat.get_features(sequences=data_measurement['event_sequence'],
                                                       patterns=patterns[aggregation],
                                                       max_span=max_span,
                                                       drop_pattern_frequency=False)

            encodings = encodings.drop('sequence', axis=1).add_suffix(f'_{aggregation}')
            encodings_list.append(encodings)
            # print(encodings_training)

        return pd.concat(encodings_list, axis=1)


