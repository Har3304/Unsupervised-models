import numpy as np

class SilhouetteScore:
    def __init__(self):
        pass
    def _intra_cluster_distance(self, X, labels, cluster):        
        cluster_points = X[labels == cluster]
        if len(cluster_points) <= 1:
            return 0        
        distances = np.linalg.norm(cluster_points[:, np.newaxis] - cluster_points, axis=2)
        return np.sum(distances) / (len(cluster_points) * (len(cluster_points) - 1))
    def _nearest_cluster_distance(self, X, labels, current_cluster):        
        current_points = X[labels == current_cluster]
        other_clusters = [c for c in np.unique(labels) if c != current_cluster]
        min_mean_dist = np.inf
        for c in other_clusters:
            other_points = X[labels == c]
            distances = np.linalg.norm(current_points[:, np.newaxis] - other_points, axis=2)
            mean_dist = np.mean(distances)
            if mean_dist < min_mean_dist:
                min_mean_dist = mean_dist
        return min_mean_dist
    def score(self, X, labels):        
        unique_clusters = np.unique(labels)
        n_clusters = len(unique_clusters)
        if n_clusters < 2:
            raise ValueError("Silhouette score requires at least 2 clusters.")
        silhouette_values = []
        for cluster in unique_clusters:
            a_i = self._intra_cluster_distance(X, labels, cluster)
            b_i = self._nearest_cluster_distance(X, labels, cluster)
            s_i = (b_i - a_i) / max(a_i, b_i) if max(a_i, b_i) != 0 else 0
            silhouette_values.append(s_i)
        return np.mean(silhouette_values)
