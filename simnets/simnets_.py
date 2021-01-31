# Author: Nick Tolley <nicholas_tolley@brown.edu>

import numpy as np
import numba
import umap
from sklearn.manifold import TSNE

from sklearn.base import BaseEstimator
from sklearn.utils import check_random_state, check_array
from sklearn.utils.validation import check_is_fitted
from sklearn.metrics import pairwise_distances

from .distances import vpTrialSimilarityMatrix, simnets_mat


class simnets(BaseEstimator):
    """SIMNETS

    Parameters
    ----------
    st_dist : str (optional, default 'victor-purpura)
        Function used to calculate spike train distances

    Methods
    -------
    fit()
    """

    def __init__(self, st_dist='victor-purpura', unit_dist='correlation',
                 projection='tsne'):
        # self.st_dist_dict = dict('victor-purpura' = vpSpikeTimeDist)
        # self.unit_dist_dict = dict('correlation' = np.corrcoef)
        # self.projection_dict = dict('tsne' = TSNE, 'umap' = umap)

        self.st_dist = st_dist
        self.unit_dist = unit_dist
        self.projection = projection

        self.trial_sim = None
        self.unit_sim = None

    def fit(self, st_data, q=0.5):
        """Calculate neuron-neuron distance
        Parameters
        ----------
        st_data: list (n_trials) of list (n_units)
            Spike train data. The outer list contains each trial, and the inner
            list contains spike time stamps for each neuron.

        """
        self._validate_spike_trains(st_data)
        self._validate_params()

        if self.st_dist == 'victor-purpura':
            self.trial_sim = vpTrialSimilarityMatrix(st_data, q=q)

        if self.st_dist == 'correlation':
            self.unit_sim = simnets_mat(self.trial_sim)

    def _validate_spike_trains(self, st_data):
        num_trials = len(st_data)
        num_units = [len(st_data[idx] for idx in range(num_trials))]

        #Ensure same number of neurons across trials
        if not np.all(num_units == num_units[0]):
            raise ValueError

    def _validate_params(self):
        if self.st_dist not in ['victor-purpura']:
            raise ValueError

        if self.unit_dist not in ['correlation']:
            raise ValueError
