# Author: Nick Tolley <nicholas_tolley@brown.edu>

import numpy as np
import matplotlib.pyplot as plt
import umap
from sklearn.manifold import TSNE

from sklearn.base import BaseEstimator
from scipy.spatial.distance import pdist
from scipy.spatial.distance import squareform
from .distances import TrialSimilarityMatrix, get_st_dist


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
    projection : str(optional, default 'tsne'):
        Function used to project unit similarity matrix into a
        low dimensional embedding. Utilizes methods from
        sklearn.manifold. Available methods:
            * Isomap
            * LocallyLinearEmbedding
            * MDS
            * SpectralEmbedding
            * TSNE
            * locally_linear_embedding
            * smacof
            * spectral_embedding
            * trustworthiness

    Methods
    -------
    fit()

    plot()

    Attributes
    ----------

    """

    def __init__(self, st_dist='victor-purpura', unit_dist='correlation',
                 projection='tsne', st_kwargs=None, unit_kwargs=None):
        self.st_dist = st_dist
        self.unit_dist = unit_dist
        self.projection = projection

        self.num_units = None
        self.num_trials = None
        self.trial_sim = None
        self.unit_sim = None
        self.points = None

        self._validate_params()

    def fit(self, st_data, st_args=None):
        """Calculate neuron-neuron distance
        Parameters
        ----------
        st_data : list (n_units) of list (n_trials)
            Spike train data. The outer list corresponds to each neuron.
            The inner list contains the neuron's spike trains for each trial.

        q : float | int

        """
        self._validate_spike_trains(st_data)
        self._validate_params()

        self.trial_sim = list()
        st_dist_func = get_st_dist(self.st_dist)
        for unit_idx in range(self.num_units):
            self.trial_sim.append(TrialSimilarityMatrix(st_data[unit_idx],
                                  st_dist_func,
                                  st_args).reshape(-1, 1).squeeze())

        self.unit_sim = squareform(
            pdist(np.array(self.trial_sim), self.unit_dist))

        if self.projection == 'tsne':
            model = TSNE(n_components=2, perplexity=30, learning_rate=5)
            self.points = model.fit_transform(self.trial_sim)

    def plot(self):
        """Plot low dimension projection of neuron-neuron similarity matrix."""
        if self.unit_sim is None:
            raise Exception('SIMNETS.fit() must be called before plotting.')

        plt.scatter(self.points[:, 0], self.points[:, 1])
        plt.xlabel('SIMNETS1'), plt.ylabel('SIMNETS2')

    def _validate_spike_trains(self, st_data):
        num_units = len(st_data)
        trial_counts = [len(st_data[idx]) for idx in range(num_units)]

        # Ensure same number of trials across neurons
        if not np.all(np.array(trial_counts) == trial_counts[0]):
            raise ValueError

        self.num_trials = trial_counts[0]
        self.num_units = num_units

    def _validate_params(self):
        for param in [self.st_dist, self.unit_dist, self.projection]:
            if not isinstance(param, str):
                raise ValueError

        if self.st_dist not in ['victor-purpura']:
            raise ValueError

        # if self.unit_dist not in ['correlation']:
        #     raise ValueError

        if self.projection not in ['tsne']:
            raise ValueError
