

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, fetch_california_housing, load_wine
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, RandomForestRegressor
from sklearn.metrics import mean_squared_error, classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer



# QUESTION 2: Training a Perceptron - Sorting Books

print("\n" + "="*80)
print("QUESTION 2: Perceptron - Book Classification (Fiction vs Non-Fiction)")
print("="*80)

class Perceptron:
    def __init__(self, eta=0.01, n_iter=50, random_state=1):
        self.eta = eta
        self.n_iter = n_iter
        self.random_state = random_state
        
    def fit(self, X, y):
        rgen = np.random.RandomState(self.random_state)
        self.w_ = rgen.normal(loc=0.0, scale=0.01, size=1 + X.shape[1])
        self.errors_ = []
        
        for _ in range(self.n_iter):
            errors = 0
            for xi, target in zip(X, y):
                update = self.eta * (target - self.predict(xi))
                self.w_[1:] += update * xi
                self.w_[0] += update
                errors += int(update != 0.0)
            self.errors_.append(errors)
        return self
    
    def net_input(self, X):
        return np.dot(X, self.w_[1:]) + self.w_[0]
    
    def predict(self, X):
        return np.where(self.net_input(X) >= 0.0, 1, -1)

# Datasets for Perceptron
X = np.array([[2,3],[1,1],[4,5]])
y = np.array([1,-1,1])

# Train Perceptron
ppn = Perceptron(eta=0.01, n_iter=50, random_state=1)
ppn.fit(X, y)

print(f"\n2.1: Prediction for book [3, 2]: {ppn.predict(np.array([[3, 2]]))}")
print("     Meaning: -1 = Non-Fiction, 1 = Fiction")

print(f"\n2.2: Total misclassifications across 10 epochs: {sum(ppn.errors_[:10])}")

print("\n2.3: Why error rate reaches zero by epoch 7:")
print("     - The Perceptron algorithm converges when data is linearly separable")
print("     - By epoch 7, the weights have been adjusted to correctly classify all samples")
print("     - The decision boundary has been found that separates all points correctly")

# Visualize learning
plt.figure(figsize=(10, 4))
plt.plot(range(1, len(ppn.errors_) + 1), ppn.errors_, marker='o')
plt.xlabel('Epochs')
plt.ylabel('Number of Misclassifications')
plt.title('Perceptron Learning Performance')
plt.grid(True)
plt.tight_layout()
plt.savefig('perceptron_learning.png', dpi=150, bbox_inches='tight')
print("\n[Saved: perceptron_learning.png]")

# QUESTION 3: SVM vs Logistic Regression - Iris Classification

print("\n" + "="*80)
print("QUESTION 3: SVM vs Logistic Regression (Setosa vs. Versicolor)")
print("="*80)

iris = load_iris()
X = iris.data[:100, [2,3]]  # First 100 samples (Setosa vs Versicolor)
y = iris.target[:100]

# Train models
lr = LogisticRegression().fit(X, y)
svm = SVC(kernel='linear').fit(X, y)

print(f"\n3.1: Logistic Regression Accuracy: {lr.score(X, y):.4f}")
print(f"     SVM Accuracy: {svm.score(X, y):.4f}")
print("\n     SVM typically provides clearer separation because:")
print("     - It maximizes the margin between classes")
print("     - Finds the optimal hyperplane that best separates the data")
print("     - Less sensitive to outliers due to support vectors")

print("\n3.2: Advantage of SVM with kernel functions:")
print("     - Can handle non-linear decision boundaries")
print("     - Maps data to higher-dimensional space implicitly")
print("     - Separates classes that aren't linearly separable in original space")
print("     - Logistic Regression is limited to linear boundaries")


# QUESTION 4: Data Preprocessing - Feature Scaling and Encoding

print("\n" + "="*80)
print("QUESTION 4: Data Preprocessing")
print("="*80)

# Sample data
data = np.array([[np.nan,'Fiction',200],
                 [25,'Non-fiction',150],
                 [30,'Fiction',np.nan]], dtype=object)

# Handle missing values
imputer = SimpleImputer(strategy='mean')
data_numeric = imputer.fit_transform(data[:,[0,2]].astype(float)).reshape(-1,1).ravel()

# Encode categorical
encoder = OneHotEncoder()
categories = encoder.fit_transform(data[:,1].reshape(-1,1)).toarray()

# Scale numerical
scaler = StandardScaler()
pages = scaler.fit_transform(data[:,2].astype(float).reshape(-1,1))

print("\n4.1: Importance of feature scaling:")
print("     - Ensures all features contribute equally to the model")
print("     - Prevents features with larger magnitudes from dominating")
print("     - Speeds up gradient descent convergence")
print("     - Critical for distance-based algorithms (SVM, KNN, K-Means)")

print("\n4.2: Problems with unencoded categorical variables:")
print("     - Model treats them as ordinal numbers with inherent order")
print("     - Creates false mathematical relationships")
print("     - 'Fiction' vs 'Non-fiction' would be treated as 0 < 1")
print("     - Leads to incorrect predictions and poor model performance")


# QUESTION 5: PCA - Dimensionality Reduction

print("\n" + "="*80)
print("QUESTION 5: Principal Component Analysis (PCA)")
print("="*80)

iris = load_iris()
X_pca = PCA(n_components=2).fit_transform(iris.data)

explained_variance = PCA(n_components=2).fit(iris.data).explained_variance_ratio_
total_variance = sum(explained_variance) * 100

print(f"\n5.1: Variance captured by first two principal components: {total_variance:.2f}%")
print(f"     PC1: {explained_variance[0]*100:.2f}%")
print(f"     PC2: {explained_variance[1]*100:.2f}%")

print("\n5.2: Why PCA is effective for visualizing high-dimensional data:")
print("     - Reduces dimensions while retaining maximum variance")
print("     - Projects data onto directions of greatest variation")
print("     - Allows 2D/3D visualization of complex multi-dimensional data")
print("     - Removes redundancy by eliminating correlated features")
print("     - Preserves the structure and relationships in the data")


# QUESTION 6: Model Evaluation & Hyperparameter Tuning

print("\n" + "="*80)
print("QUESTION 6: Cross-Validation and Hyperparameter Tuning")
print("="*80)

iris = load_iris()
X, y = iris.data, iris.target

params = {'C':[0.01,0.1,1,10]}
grid = GridSearchCV(LogisticRegression(max_iter=1000), params, cv=5)
grid.fit(X, y)

print(f"\n     Best C parameter: {grid.best_params_['C']}")
print(f"     Best cross-validation score: {grid.best_score_:.4f}")

print("\n6.1: Why cross-validation is more reliable:")
print("     - Uses multiple different train/validation splits")
print("     - Reduces variance in performance estimates")
print("     - Not dependent on a single random split")
print("     - Provides better assessment of generalization")
print("     - Uses entire dataset for both training and validation")

print("\n6.2: How hyperparameter tuning prevents overfitting:")
print("     - Finds optimal balance between complexity and generalization")
print("     - Regularization parameters control model flexibility")
print("     - Validation on unseen data prevents memorization")
print("     - Ensures model learns general patterns, not noise")
print("     - Grid search tests parameters systematically")

# QUESTION 7: Ensemble Learning - Bagging vs Boosting

print("\n" + "="*80)
print("QUESTION 7: Ensemble Learning (Random Forest vs AdaBoost)")
print("="*80)

wine = load_wine()
X, y = wine.data, wine.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

rf = RandomForestClassifier().fit(X_train, y_train)
ada = AdaBoostClassifier().fit(X_train, y_train)

rf_score = rf.score(X_test, y_test)
ada_score = ada.score(X_test, y_test)

print(f"\nRandom Forest (Bagging) Accuracy: {rf_score:.4f}")
print(f"AdaBoost (Boosting) Accuracy: {ada_score:.4f}")

print("\n7.1: Why ensemble models outperform individual models:")
print("     - Combines predictions from multiple models")
print("     - Different models make different errors that cancel out")
print("     - Reduces variance (Bagging) and bias (Boosting)")
print("     - More robust to outliers and noisy data")
print("     - Wisdom of crowds - collective decision is better")

print("\n7.2: Bagging vs Boosting comparison:")
if rf_score > ada_score:
    print(f"     Random Forest performed better ({rf_score:.4f} vs {ada_score:.4f})")
    print("     - Bagging reduces variance through parallel training")
    print("     - Better for high-variance, complex models")
    print("     - More robust to outliers")
else:
    print(f"     AdaBoost performed better ({ada_score:.4f} vs {rf_score:.4f})")
    print("     - Boosting reduces bias through sequential training")
    print("     - Focuses on hard-to-classify examples")
    print("     - Better when base learners are weak")


# QUESTION 8: Sentiment Analysis with TF-IDF

print("\n" + "="*80)
print("QUESTION 8: Sentiment Analysis - Robot Librarian as Movie Critic")
print("="*80)

docs = ["I loved the book", "Terrible story", "Amazing characters"]
y = [1, 0, 1]

tfidf = TfidfVectorizer()
X = tfidf.fit_transform(docs)

clf = LogisticRegression().fit(X, y)
prediction = clf.predict(tfidf.transform(["The book was good"]))

print(f"\n8.1: Sentiment prediction for 'The book was good': {prediction[0]}")
print(f"     {['Negative', 'Positive'][prediction[0]]} sentiment")
print("\n     The model assigns positive sentiment because:")
print("     - 'good' has high TF-IDF weight as a positive indicator")
print("     - Similar to 'loved' and 'amazing' in training data")
print("     - Logistic Regression learned positive associations")

print("\n8.2: Why text preprocessing is crucial:")
print("     - Tokenization: Breaks text into meaningful units")
print("     - Stopword removal: Eliminates noise (the, is, a, an)")
print("     - Reduces feature space and computational cost")
print("     - Focuses model on sentiment-bearing words")
print("     - Improves generalization and accuracy")
print("     - Without preprocessing, common words dominate")


# QUESTION 9: Linear Regression vs Random Forest Regression

print("\n" + "="*80)
print("QUESTION 9: Regression Analysis - Predicting Book Prices")
print("="*80)

data = fetch_california_housing()
X, y = data.data, data.target

lr = LinearRegression().fit(X, y)
rf = RandomForestRegressor().fit(X, y)

lr_mse = mean_squared_error(y, lr.predict(X))
rf_mse = mean_squared_error(y, rf.predict(X))

lr_rmse = np.sqrt(lr_mse)
rf_rmse = np.sqrt(rf_mse)

print(f"\n9.1: Linear Regression RMSE: {lr_rmse:.4f}")
print(f"     Random Forest RMSE: {rf_rmse:.4f}")
print(f"\n     {'Random Forest' if rf_rmse < lr_rmse else 'Linear Regression'} achieved lower RMSE")

print("\n9.2: Why Random Forest can outperform Linear Regression:")
print("     - Captures non-linear relationships between features")
print("     - Handles feature interactions automatically")
print("     - More robust to outliers")
print("     - No assumption of linearity required")
print("     - Can model complex patterns")
print("     - Linear Regression assumes linear relationship with target")


# QUESTION 10: K-Means Clustering - Grouping Books Without Labels

print("\n" + "="*80)
print("QUESTION 10: K-Means Clustering (Unsupervised Learning)")
print("="*80)

iris = load_iris()
km = KMeans(n_clusters=3, random_state=1).fit(iris.data)

print(f"\n10.1: First 10 cluster labels: {km.labels_[:10]}")
print(f"      True species labels:     {iris.target[:10]}")

# Calculate alignment accuracy
from sklearn.metrics import adjusted_rand_score
ari = adjusted_rand_score(iris.target, km.labels_)

print(f"\n      Adjusted Rand Index: {ari:.4f}")
print("\n      Do clusters align with true species?")
if ari > 0.7:
    print("      YES - Strong alignment observed")
else:
    print("      PARTIALLY - Some misalignment exists")

print("\n      Explanation:")
print("      - K-Means uses distance-based clustering without true labels")
print("      - Success depends on how well-separated species are in feature space")
print("      - Iris setosa is well-separated, but versicolor/virginica overlap")
print("      - Algorithm minimizes within-cluster variance, not classification accuracy")
print("      - Label assignment is arbitrary (cluster 0 might be species 2, etc.)")

print("\n" + "="*80)
print("EXAM COMPLETE - Robot Librarian Has Learned!")
print("="*80)