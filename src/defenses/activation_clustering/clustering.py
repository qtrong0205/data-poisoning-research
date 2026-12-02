"""Per assigned-label PCA and two-cluster Activation Clustering."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

def activation_clustering(
    features,
    labels,
    n_components=10,
    k=2,
    size_thr=0.35,
    sil_thr=0.15,
    min_size=20,
    seed=0,
):
    """Return flagged mask, per-class details, and PCA-2 coordinates.

    The smaller K-means cluster is flagged only when both configured
    size and silhouette criteria are met.  Small or degenerate classes
    are recorded as skipped and left unflagged.
    """
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels)
    if features.ndim != 2 or len(features) != len(labels):
        raise ValueError("features must be 2D and match labels in length")
    if not len(labels):
        raise ValueError("Cannot cluster an empty dataset")
    if k != 2:
        raise ValueError("Activation Clustering currently requires k=2")

    flagged = np.zeros(len(labels), dtype=bool)
    info = {}
    pca_2d = np.full((len(labels), 2), np.nan, dtype=np.float32)
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        detail = {"sample_count": int(len(idx)), "status": "skipped"}
        info[int(label)] = detail
        if len(idx) < max(min_size, 3):
            detail["reason"] = "below_min_class_size"
            continue

        class_features = features[idx]
        max_components = min(n_components, len(idx) - 1, class_features.shape[1])
        if max_components < 1 or np.unique(class_features, axis=0).shape[0] < 2:
            detail["reason"] = "insufficient_feature_variation"
            continue

        reduced = PCA(n_components=max_components, random_state=seed).fit_transform(
            class_features
        )
        # Keep a separate two-dimensional view for the diagnostic plot.
        plot_components = min(2, len(idx) - 1, class_features.shape[1])
        if plot_components == 1:
            plot_coords = np.column_stack((reduced[:, 0], np.zeros(len(idx))))
        else:
            plot_coords = PCA(n_components=2, random_state=seed).fit_transform(
                class_features
            )
        pca_2d[idx] = plot_coords[:, :2]

        cluster_labels = KMeans(
            n_clusters=2, n_init=10, random_state=seed
        ).fit_predict(reduced)
        counts = np.bincount(cluster_labels, minlength=2)
        relative_sizes = counts / len(idx)
        if np.unique(cluster_labels).size < 2:
            detail["reason"] = "kmeans_returned_one_cluster"
            continue
        silhouette = float(silhouette_score(reduced, cluster_labels))
        small_cluster = int(np.argmin(counts))
        should_flag = bool(
            relative_sizes[small_cluster] < size_thr and silhouette > sil_thr
        )
        flagged[idx] = cluster_labels == small_cluster if should_flag else False
        detail.update({
            "status": "clustered",
            "relative_size": relative_sizes.tolist(),
            "silhouette": silhouette,
            "flagged_cluster": small_cluster if should_flag else None,
            "flagged_count": int(np.count_nonzero(cluster_labels == small_cluster))
            if should_flag else 0,
            "criterion_met": should_flag,
        })

    return flagged, info, pca_2d
