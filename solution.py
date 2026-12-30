
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import completeness_score, v_measure_score


def cluster_articles(data):

    X = np.asarray(data["vectors"])
    Y = np.asarray(data["group"])

    params = {
        "n_clusters": 10,
        "random_state": 2,
        "tol": 0.05,
        "max_iter": 50
    }

    # K-Means on original 100-dimensional data
    km_100 = KMeans(**params)
    labels_100 = km_100.fit_predict(X)

    # PCA dimensionality reduction: 100D to 10D
    pca = PCA(n_components=10, random_state=2)
    X_reduced = pca.fit_transform(X)

    # K-Means on reduced data
    km_10 = KMeans(**params)
    labels_10 = km_10.fit_predict(X_reduced)

    return {
        "nobs_100": np.bincount(
            labels_100, minlength=10
        ).tolist(),

        "nobs_10": np.bincount(
            labels_10, minlength=10
        ).tolist(),

        "pca_explained": float(
            np.sum(pca.explained_variance_ratio_)
        ),

        "cs_100": float(
            completeness_score(Y, labels_100)
        ),

        "cs_10": float(
            completeness_score(Y, labels_10)
        ),

        "vms_100": float(
            v_measure_score(Y, labels_100)
        ),

        "vms_10": float(
            v_measure_score(Y, labels_10)
        )
    }
