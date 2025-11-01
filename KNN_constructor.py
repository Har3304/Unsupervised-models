import numpy as np
from collections import Counter

class KNN:
   def __init__(self, n_neighbors=3, metric='euclidean', weights='uniform', mode='classification'):
      self.k=n_neighbors
      self.metric=metric
      self.weights=weights
      self.mode=mode

   def distance(self, x1, x2):
      if self.metric=='euclidean':
         return np.sqrt(np.sum((x1 - x2)**2))
      elif self.metric=='manhattan':
         return np.sum(np.abs(x1 - x2))
      elif self.metric=='minkowski':
         p=3
         return np.sum(np.abs(x1 - x2)**p)**(1/p)
      else:
         raise ValueError("Unknown distance metric")
   
   def fit(self, x, y):
      self.x_train=np.array(x)
      self.y_train=np.array(y)
   
   def predict_one(self, x):
      distances=np.array(self.distance(x, x_train) for x_train in self.x_train)
      k_indices=np.argsort(distances)[:self.k]
      k_labels=self.y_train[k_indices]
      k_distances=distances[k_indices]

      if self.weights=='distance':
         k_distances=np.where(k_distances==0, 1e-9, k_distances)
         weights=1/k_distances
      else:
         weights=np.ones_like(k_distances)
      
      if self.mode=='classification':
         label_weights={}
         for label, w in zip(k_labels, weights):
            label_weights[label]=label_weights.get(label, 0)+w
         return max(label_weights, key=label_weights.get)
      elif self.mode=='regression':
         return np.sum(k_labels*weights)/np.sum(weights)
      else:
         return ValueError("Unknown mode")
      
   def predict(self, x):
      x=np.array(x)
      return np.array([self.predict_one(x) for x in X])
