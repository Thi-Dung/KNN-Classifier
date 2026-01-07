#!/usr/bin/env python
# coding: utf-8

# # Import Libraries

# In[1]:


import pandas as pd
import numpy as np
import time
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.base import BaseEstimator, TransformerMixin
from scipy.stats import mode
import matplotlib.pyplot as plt
from sklearn.feature_selection import SelectKBest, mutual_info_classif


# # Load Data

# In[2]:


train = pd.read_csv("training.csv")
train.columns = train.columns.str.strip() 

test = pd.read_csv("test.csv")
test.columns = test.columns.str.strip() 


# In[3]:


train.columns


# In[4]:


NOMINAL_COLS = [
    "Marital status",
    "Application mode",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",      
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation"
]




# In[ ]:





# # Data Preprocessing

# In[5]:


class DataPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, topk_features):
        self.topk_features = topk_features
        self.selector = None
        self.scaler = None
        self.feature_names = None
        self.nominal_columns = []  

    def _valid_nominals(self, X):
        # only keep columns that are truly present
        return [c for c in self.nominal_columns if c in X.columns]

    def fit(self, X, y=None):
        if y is None:
            raise ValueError("y cannot be None for feature selection.")
        X = X.copy()
        #only try to one hot encode the columns that are actually present in X
        nominals = self._valid_nominals(X)
        # one-hot only existing nominals; if none, X unchanged
        X = pd.get_dummies(X, columns=nominals, dtype=int)
        #get current columns names after one hot encoded
        self.feature_names = X.columns.to_list()

        # handle 'all' / None / too-large k safely. 
        if self.topk_features is None or self.topk_features =='all':
            k=X.shape[1]
        else:
            request_k= int(self.topk_features)
            k= min(request_k,X.shape[1])  # if request K is larger than number of columns after one hot encoded. this will take the min of it
     

        self.selector = None
        
        X_work = X.astype(float)
        if k < X.shape[1]:
            self.selector = SelectKBest(score_func=mutual_info_classif, k=k)
            X_selected = self.selector.fit_transform(X_work, y)
        else:
            X_selected = X_work.values

        self.scaler = StandardScaler()
        self.scaler.fit(X_selected)
        return self

    def transform(self, X):
        X = X.copy()

        nominals = self._valid_nominals(X)
        # X is data frame holding orginal columns + one hot encoded columns
        X = pd.get_dummies(X, columns=nominals, dtype=int)

        # align to training columns; missing -> 0, extras dropped
        X = X.reindex(columns=self.feature_names, fill_value=0)

        if self.selector is not None:
            X_selected = self.selector.transform(X.astype(float))
        else:
            X_selected = X.astype(float).values

        X_scaled = self.scaler.transform(X_selected)
        return X_scaled     # return a Numpy array of floats (data set) which already selected best K values, do one hot encoded and 
                            # columns already scaled
        

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


# # KNN implementation from Scratch

# In[6]:


class KNN():
    def __init__(self, k=9, similarity_function='cosine'):
        # initialize no.of neighbors and the similarity function
        self.k = k
        self.similarity_function = similarity_function
        self.train = None
        self.target = None
        self.test = None
        self.similarity = None
        self.topk_indices = None
        self.most_frequent_labels = None

    def fit(self, train, target):
        '''
        Store the training data and labels.
        '''
        self.train = np.asarray(train)
        self.target = np.asarray(target)

    def predict(self, test):
        '''
        Predict the label for each test data point.
        '''
        self.test = np.asarray(test)

        # calculate similarity/distance
        if self.similarity_function == 'euclidean':
            self.similarity = self.euclidean_distance()
        else:
            self.similarity = self.cosine_similarity()

        # get indices of k nearest neighbors for each test point
        # argsort along axis=1 sorts each row
        sorted_indices = np.argsort(self.similarity, axis=1)
        # keep only the first k indices
        topk_indices = sorted_indices[:, :self.k]
        self.topk_indices = topk_indices

        # get the most frequent label from the top k neighbors
        self.most_frequent_labels = self.get_frequent_label()

        return self.most_frequent_labels     #returns a NumPy array of predicted class labels, one per test sample

    def euclidean_distance(self):
        '''
        Calculate Euclidean distance between test and train data.
        Returns an array of shape [n_test, n_train].
        '''
        # (x-y)^2 = x^2 + y^2 - 2xy
        test_sq = np.sum(self.test**2, axis=1, keepdims=True)    # [n_test, 1]
        
        train_sq = np.sum(self.train**2, axis=1, keepdims=True)  # [1, n_train]
        
        train_sq = train_sq.T
        
        cross = self.test @ self.train.T

        dist_sq = test_sq + train_sq - 2 * cross

        dist_sq = np.clip(dist_sq, 0, None)

        dist = np.sqrt(dist_sq)
      
        return dist

    def cosine_similarity(self):
        '''
        Calculate Cosine similarity. Return -similarity so smaller = closer.
        '''
        dot_products = self.test @ self.train.T

        test_norm = np.linalg.norm(self.test, axis=1, keepdims=True)


        train_norm = np.linalg.norm(self.train, axis=1, keepdims=True)
        train_norm = train_norm.T

        # Denominator = product of test and train norms
        denominator = test_norm * train_norm

        denominator = denominator + 1e-12 # avoid division by 0

        similarity = dot_products / denominator
        
        return -similarity  # smaller = more similar

    def get_frequent_label(self):
        '''
        Get most common label among top k neighbors for each test point.
        '''
        neighbor_labels = self.target[self.topk_indices]  # shape: [n_test, k]
        
        most_repeated_values, counts = mode(neighbor_labels, axis=1,keepdims=False)
        
        return most_repeated_values

    def get_accuracy(self, labels):
        '''
        Compare predicted labels with ground truth labels.
        '''
        labels = np.asarray(labels)
        return np.mean(self.most_frequent_labels == labels)


# # Plotting the results

# In[7]:


def plot(results, k_values, metrics, topk_values):
 

    # Create subplots based on the number of topk_values and metrics
    n_rows, n_cols = len(topk_values), len(metrics)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 8), sharey=True)
    
    fig.suptitle("KNN accuracy across k, metric, and top-k features", fontsize=14)

    # make axes  as 2D
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)

    # Iterate over topk values and metrics
    for i, topk in enumerate(topk_values):
        for j, metric in enumerate(metrics):
            # Access the appropriate subplot
            ax = axes[i, j]

            # Filter the results for the current topk and metric combination
            filtered_result = [r for r in results if r["topk"] == topk and r["metric"] == metric]
            # Extract the accuracies for the current topk and metric
            if filtered_result:
                accuracies = filtered_result[0]["accuracies"]  # list aligned with k_values
            else:
                accuracies = [np.nan] * len(k_values)
            # Find the index of the best k (the one with the highest accuracy)
            if np.all(np.isnan(accuracies)):
                max_index = None
            else:
                max_index = int(np.nanargmax(accuracies))

            # Plot the accuracies for different k values
            ax.plot(k_values, accuracies, marker='o', label='Accuracy')

            # Highlight the best k value on the plot
            if max_index is not None:
                ax.scatter([k_values[max_index]], [accuracies[max_index]],
                           s=70, marker='*', label=f'Best k={k_values[max_index]}')

            # Set the title for the subplot
            ax.set_title(f"topk={topk}, metric={metric}")
            ax.set_xlabel("k (neighbors)")

            # Set the y-label for the first column of plots
            if j == 0:
                ax.set_ylabel('Accuracy')

            # Add a legend 
            ax.legend()
            ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


# # Cross Validation

# In[8]:


'''
Cross validation to find the best no.of nearest neighbors, similarity/distance metric and no.of topk best features/columns.
First shuffle the entire train data and divide it into k roughly equal sized folds 
The training and evaluation process is repeated 'k' times, with each iteration using a different fold as the test set and the remaining k-1 folds as the training set.
The K-nearest neighbors model is used to predict the labels of the test set using the remaining (k-1) folds as train.
The cross validation function should return the best no.of neighbors, metric and no.of topk features
'''

def cross_validation_and_prediction(train):
    
    k_values = list(range(11,16,2))  # try odd neighbor counts: 3,5,7,9,11,13,15. This is value for K nearest neighbor
    metrics = ['cosine', 'euclidean'] # formula to compute the distances
    topk_values = [12,20,26]              #How many features to keep after one-hot code

    # Take a random sample of 100% of the rows.If you  rerun the code, you’ll get the same shuffled row order with the same columns.. resets them back to clean 0,1,2,…. drop=True makes sure the old index column isn’t kept..
    shuffled_train = train.sample(frac=1.0,random_state=42).reset_index(drop=True) #this line makes sure your K-fold CV is fair and reproducible.
    n_splits = 5  # number of k-folds. this will split training data into 5 bins/ folds
    
    fold_size = len(shuffled_train) // n_splits
    # indices means row numbers
    train_indices = [] # all the other row numbers. not include the test_indices
    test_indices = []  # the row numbers you’re holding out this round.

    '''
    Now, split the indices into folds and store them in the respective lists.
    For each fold, you should assign the test indices for that fold, 
    and the remaining indices should be used as train indices.
    '''
    
    for i in range(n_splits):
        # Define a start and end. Indices from start to end can be considered as test indices and remaining as train indices 
        start = i * fold_size;
        if i< n_splits-1:
            end=(i+1) *fold_size
        else:
            end=len(shuffled_train)
            
        test_idx = np.arange(start, end)
        train_idx = np.concatenate([np.arange(0, start), np.arange(end, len(shuffled_train))])
        # lists of arrays
        test_indices.append(test_idx)
        train_indices.append(train_idx)
    
    start = time.time()

    results = []
    best_k = None
    best_metric = None
    best_topk = None
    best_accuracy = 0


    for topk in topk_values:
        for metric in metrics:
            accuracies = []
            for k in k_values:
                acc = 0
               
                for fold in range(n_splits):
                    # Extract the train and test data for the current fold using the train and test indices
                    train_data = shuffled_train.iloc[train_indices[fold]]
                    test_data = shuffled_train.iloc[test_indices[fold]]
                    

                    # Preprocess the data: Initialize the preprocessor with the topk features and split the target and feature columns
                    preprocessor = DataPreprocessor(topk)
                    preprocessor.nominal_columns= NOMINAL_COLS
                    
                    # Split the target and drop the target column from train and test data
                    target = train_data["Target"].values
                    train_data = train_data.drop(columns=["Target"])
                    gt = test_data["Target"].values
                    test_data = test_data.drop(columns=["Target"])

                    

                    # Fit and transform the training data, and transform the test data
                    
                    # float Numpy array, k-best features, already one hot encoded+ scaled. Updated of raw train_data
                    train_scaled = preprocessor.fit_transform(train_data,target)
                    
                    # float Numpy array, k-best features, already one hot encoded+ scaled. Updated of raw train_data
                    test_scaled =  preprocessor.transform(test_data)

                    # at this point i have 2 data set cleaned : train_scaled and test_scaled and the cleaner and the selector 

                    # Fit the KNN model on the scaled training data
                    knn =  KNN(k=k,similarity_function= metric)
                    knn.fit(train_scaled,target)

                    # Predict the labels for the test data
                    predictions = knn.predict(test_scaled)

                    # Calculate and accumulate accuracy for the fold, make use of get_accuracy() method from knn class
                    acc += (predictions ==gt).mean()
                
                avg_acc = acc / n_splits
                accuracies.append(avg_acc)
                
                if avg_acc > best_accuracy:
                    best_accuracy = avg_acc
                    best_k = k
                    best_metric =metric 
                    best_topk = topk
            
            print(f"CV done for {topk} best features with {metric}")
            results.append({'metric': metric, 'topk': topk, 'accuracies':accuracies})

    end = time.time()
    elapsed_time_minutes = (end - start) / 60
    
    
    print(f"5-fold CV took {elapsed_time_minutes:.2f} minutes to execute.")
    print(f"Max accuracy is {best_accuracy:.3f} and occurs at k = {best_k}, metric = {best_metric}, topk = {best_topk}")
    plot(results, k_values, metrics, topk_values)
    return best_k, best_metric, best_topk


# In[9]:


best_k, best_metric, best_topk = cross_validation_and_prediction(train)


# # Prediction on Test set

# In[10]:


def prediction_on_test(train, test, knn, topk, save_predictions):
    # Preprocess the training and test data with the selected top-k features
    preprocessor = DataPreprocessor(topk_features=topk)
    preprocessor.nominal_columns = NOMINAL_COLS 

    target = train["Target"].values              # last column is the label
    X_train = train.drop(columns=["Target"])     # drop label
    X_test = test.copy()

    # Fit the preprocessor on train, transform both
    X_train_scaled = preprocessor.fit_transform(X_train, target)
    X_test_scaled = preprocessor.transform(X_test)

    # Fit the KNN model on the preprocessed training data
    knn.fit(X_train_scaled, target)

    # Make predictions on the preprocessed test data
    predictions = knn.predict(X_test_scaled)

    # Write predictions to a file in the required format
    with open(save_predictions, "w") as f:
        for p in predictions:
            f.write(str(int(p)) + "\n")

    print(f"Saved Predictions on test set to {save_predictions} file")


# In[11]:


knn = KNN(k=best_k,similarity_function=best_metric)  # Initialize the KNN class with the best parameters that are obtained after cross validation
filename ="my_predictions.txt"  # You have to save the predictions on test set to a file
prediction_on_test(train, test, knn, best_topk, filename)


# In[ ]:





# In[ ]:




