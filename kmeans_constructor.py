import numpy as np

class Kmeans():
  def __init__(self, n_clusters=3, max_iter=1000, tolerance=1e-4, random_state=0)
    self.n_clusters=n_clusters
    self.max_iter=max_iter
    self.tolerance=tolerance
    self.random_state=random_state
    self.centroids=None
    self.labels=None
    self.inertia=None
  def fit(self, X):
    if self.random_state:
      np.random.seed(self.random_state)
    n_samples, n_features=X.shape
    random_indices=np.random.choice(n_samples, self.n_clusters, replace=False)
    self.centroids=X[random_indices]
    for i in range(self.max_iter):
      distances=np.linalg.norm(X[:, np.newaxis]-self.centroids, axis=2)
      labels=np.argmin(distances, axis=1)
      new_centroids=np.array(X[labels==l].mean(axis=0) for l in range(self.n_clusters))    
      if np.linalg.norm(self.centroids-new_centroids)<self.tolerance:
        break
      self.centroids=new_centroids
    self.labels=labels
    self.intertia=np.sum(np.min(distances, axis=1))
  def predict(self, X):
    distances=np.linalg.norm(X[:, np.newaxis]-self.centroids, axis=2)
    return np.argmin(distances, axis=1)
  def inertia(self):
    return self.inertia
  def fit_predict(self, X):
    self.fit(X)
    return self.predict(X)
