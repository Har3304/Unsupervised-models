import numpy as np
from sklearn.metrics import silhouette_score

class KMeansAuto:
    def __init__(self, k_range=(2, 10), max_iter=300, tol=1e-4, random_state=None):        
        self.k_range = k_range
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.best_k = None
        self.best_model = None
        self.best_score = None

    class KMeans:
        def __init__(self, n_clusters=3, max_iter=300, tol=1e-4, random_state=None):
            self.n_clusters = n_clusters
            self.max_iter = max_iter
            self.tol = tol
            self.random_state = random_state
            self.centroids = None
            self.labels_ = None
            self.inertia_ = None
        def fit(self, X):
            if self.random_state:
                np.random.seed(self.random_state)
            n_samples, n_features = X.shape
            random_indices = np.random.choice(n_samples, self.n_clusters, replace=False)
            self.centroids = X[random_indices]
            for _ in range(self.max_iter):
                distances = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)
                labels = np.argmin(distances, axis=1)
                new_centroids = np.array([X[labels == i].mean(axis=0) for i in range(self.n_clusters)])
                if np.linalg.norm(self.centroids - new_centroids) < self.tol:
                    break
                self.centroids = new_centroids
            self.labels_ = labels
            self.inertia_ = np.sum((X - self.centroids[self.labels_]) ** 2)
        def predict(self, X):
            distances = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)
            return np.argmin(distances, axis=1)
    def fit(self, X):
        best_score = -1
        best_model = None
        best_k = None
        for k in range(self.k_range[0], self.k_range[1] + 1):
            model = self.KMeans(n_clusters=k, max_iter=self.max_iter, tol=self.tol, random_state=self.random_state)
            model.fit(X)
            if len(np.unique(model.labels_)) > 1:  # silhouette requires at least 2 clusters
                score = silhouette_score(X, model.labels_)
                print(f"K={k}, Silhouette Score={score:.4f}")
                if score > best_score:
                    best_score = score
                    best_model = model
                    best_k = k
        self.best_k = best_k
        self.best_model = best_model
        self.best_score = best_score
        print(f"\nBest K: {self.best_k}, Best Silhouette Score: {self.best_score:.4f}")
    def predict(self, X):
        if self.best_model is None:
            raise ValueError("Model not fitted yet. Call fit(X) first.")
        return self.best_model.predict(X)
