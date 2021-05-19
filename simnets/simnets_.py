# Author: Nick Tolley <nicholas_tolley@brown.edu>

import numpy as np
import matplotlib.pyplot as plt
import numba
from numba.typed import List

from sklearn.base import BaseEstimator
from scipy.spatial.distance import pdist
from scipy.spatial.distance import squareform
from .distances import st_distances, named_projections


class SIMNETS(BaseEstimator):
    """SIMNETS

    Parameters
    ----------
    st_dist : str (optional, default 'victor-purpura')
        Function used to calculate spike train distances.
        Available methods:
            * victor-purpura (kwargs = {q: int})
            * isi (kwargs = ...)
    unit_dist : str (optional, default 'correlation')
        Function used to calculate distance between spike train
        similarity matrices. Utilizes methods from
        sklearn.spatial.distance. Available metrics:
            * braycurtis
            * canberra
            * chebyshev
            * cityblock
            * correlation
            * cosine
            * euclidean
            * jensenshannon
            * mahalanobis
            * minkowski
            * seuclidean
            * sqeuclidean
            * wminkowski
    projection : str (optional, default 'tsne')
        Function used to project unit similarity matrix into a
        low dimensional embedding. Utilizes methods from
        sklearn.manifold. Available methods:
            * Isomap
            * MDS
            * TSNE

    Methods
    -------
    fit()

    plot()

    Attributes
    ----------
    trial_sim : list : None
        List of single neuron SSIMS maps flattened

    d_ensemble : array like  : None
        Single neuron SSIMS maps concatenated to form a matrix
        of shape (num_trials, num_trials * num_units)

    """

    def __init__(self, st_dist='victor-purpura', unit_dist='correlation',
                 projection='TSNE'):
        self.st_dist = st_dist
        self.unit_dist = unit_dist
        self.projection = projection

        self.num_units = None
        self.num_trials = None
        self.trial_sim = list()
        self.d_ensemble = list()
        self.unit_sim = None
        self.simnets_points = None
        self.ssims_points = None

        self._validate_params()

    def fit(self, st_data, st_args=None, pdist_args=None,
            projection_args=None, ssims=False):
        """Calculate neuron-neuron similarity and low dimensional embedding.
        Parameters
        ----------
        st_data : list (n_units) of list (n_trials) of list (n_spikes)
                  of float.
            Spike train data. The outer list corresponds to each neuron.
            The inner list contains the neuron's spike trains for each trial.
        """
        self._validate_spike_trains(st_data)
        self._validate_params()

        trial_func = self._make_trial_func(st_distances[self.st_dist])

        for unit_idx in range(self.num_units):
            typed_st_data = List()
            for trial_idx in range(self.num_trials):
                typed_spike_data = List()
                for spike_t in st_data[unit_idx][trial_idx]:
                    typed_spike_data.append(spike_t)
                # Insert -1 to indicate empty list
                if not typed_spike_data:
                    typed_spike_data.append(-1.0)
                typed_st_data.append(typed_spike_data)

            d = trial_func(typed_st_data, st_args)
            self.trial_sim.append(d.reshape(-1, 1).squeeze())
            self.d_ensemble.append(d)
        self.d_ensemble = np.concatenate(self.d_ensemble, axis=1)

        if pdist_args is None:
            self.unit_sim = squareform(
                pdist(np.array(self.trial_sim), self.unit_dist))
        else:
            self.unit_sim = squareform(
                pdist(np.array(self.trial_sim), self.unit_dist), *pdist_args)

        projection_func = named_projections[self.projection]
        if projection_args is None:
            projection_args = {'metric': self.unit_dist}
            model = projection_func(**projection_args)
        else:
            projection_args['metric'] = self.unit_dist
            model = projection_func(**projection_args)
        self.simnets_points = model.fit_transform(self.trial_sim)
        self.ssims_points = model.fit_transform(self.d_ensemble)

    def plot(self):
        """Plot low dimension projection of neuron-neuron similarity matrix."""
        if self.unit_sim is None:
            raise Exception('SIMNETS.fit() must be called before plotting.')

        plt.scatter(self.simnets_points[:, 0], self.simnets_points[:, 1])
        plt.xlabel('SIMNETS1'), plt.ylabel('SIMNETS2')

    def plot_ssims(self):
        """Plot low dimension projection of trial-trial similarity matrix."""
        if self.unit_sim is None:
            raise Exception('SIMNETS.fit() must be called before plotting.')

        plt.scatter(self.ssims_points[:, 0], self.ssims_points[:, 1])
        plt.xlabel('SSIMS1'), plt.ylabel('SSIMS2')

    def _validate_spike_trains(self, st_data):
        num_units = len(st_data)
        trial_counts = [len(st_data[idx]) for idx in range(num_units)]
        for unit_data in st_data:
            for trial_data in unit_data:
                if not np.all(np.array(trial_data) > 0):
                    raise AssertionError('All spike times must be positive')

        # Ensure same number of trials across neurons
        if not np.all(np.array(trial_counts) == trial_counts[0]):
            raise ValueError

        self.num_trials = trial_counts[0]
        self.num_units = num_units

    def _validate_params(self):
        for param in [self.st_dist, self.unit_dist, self.projection]:
            if not isinstance(param, str):
                raise ValueError

    def _make_trial_func(self, st_dist_func):
        @numba.njit()
        def TrialSimilarityMatrix(unit_data, st_args=None):
            num_trials = len(unit_data)
            trial_similarity_matrix = np.zeros((num_trials, num_trials))

            for t1 in range(num_trials):
                for t2 in range(num_trials):
                    s1 = unit_data[t1]
                    s2 = unit_data[t2]
                    if st_args is None:
                        d = st_dist_func(s1, s2)
                    else:
                        d = st_dist_func(s1, s2, *st_args)

                    trial_similarity_matrix[t1, t2] = d

            return trial_similarity_matrix
        return TrialSimilarityMatrix
