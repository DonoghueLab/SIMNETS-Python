# Author: Nick Tolley <nicholas_tolley@brown.edu>

import numba
import numpy as np
from sklearn.manifold import (
    Isomap,
    LocallyLinearEmbedding,
    MDS,
    SpectralEmbedding,
    TSNE,
    locally_linear_embedding,
    smacof,
    spectral_embedding,
    trustworthiness)


@numba.njit()
def vpSpikeTimeDist(s1, s2, q=0.5):
    s1_size, s2_size = len(s1), len(s2)
    dmat = np.zeros((s1_size + 1, s2_size + 1))
    dmat[:, 0] = np.arange(0, s1_size + 1)
    dmat[0, :] = np.arange(0, s2_size + 1)

    for r in np.arange(1, s1_size + 1):
        for c in np.arange(1, s2_size + 1):
            d = np.abs(s1[r - 1] - s2[c - 1])
            dmat[r, c] = np.nanmin([dmat[r, c - 1] + 1, dmat[r - 1, c] + 1,
                                    dmat[r - 1, c - 1] + (q*d)])

    d = dmat[s1_size, s2_size]
    return d


@numba.njit()
def isiDist(s1, s2):
    return


st_distances = {
    'victor-purpura': vpSpikeTimeDist,
    'isi': isiDist
}

named_projections = {
    'Isomap': Isomap,
    'LocallyLinearEmbedding': LocallyLinearEmbedding,
    'MDS': MDS,
    'SpectralEmbedding': SpectralEmbedding,
    'TSNE': TSNE,
    'locally_linear_embedding': locally_linear_embedding,
    'smacof': smacof,
    'spectral_embedding': spectral_embedding,
    'trustworthiness': trustworthiness
}
