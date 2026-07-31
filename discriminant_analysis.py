™import numpy as np

class DiscriminantAnalysis:
    def __init__(self, case=1):
        """
        case 1: Sigma_i = sigma^2 * I (Euclidean Distance)
        case 2: Sigma_i = Sigma (Mahalanobis Distance, Linear Boundary)
        case 3: Sigma_i = arbitrary (Quadratic Boundary)
        """
        self.case = case
        self.classes = None
        self.means = None
        self.priors = None
        self.covariances = None
        self.shared_covariance = None
        self.avg_variance = None

    def fit(self, X, y):
        self.classes = np.unique(y)
        n_features = X.shape[1]
        n_classes = len(self.classes)
        
        self.means = np.zeros((n_classes, n_features))
        self.priors = np.zeros(n_classes)
        self.covariances = []

        for idx, c in enumerate(self.classes):
            X_c = X[y == c]
            self.means[idx, :] = X_c.mean(axis=0)
            self.priors[idx] = X_c.shape[0] / X.shape[0]
            
            # Calculate covariance for each class
            # Add small regularization to diagonal to ensure invertibility
            cov = np.cov(X_c, rowvar=False) + np.eye(n_features) * 1e-5
            self.covariances.append(cov)

        if self.case == 1:
            # Average variance across all dimensions and classes (simplified assumption)
            # Actually, Case 1 usually implies Sigma = sigma^2 * I. 
            # We can estimate sigma^2 as the average of variances across all features and classes.
            # Or more formally: average of trace of covariances / dimensions
            total_var = 0
            for cov in self.covariances:
                total_var += np.trace(cov)
            self.avg_variance = total_var / (n_classes * n_features)

        elif self.case == 2:
            # Pooled covariance matrix
            self.shared_covariance = np.mean(self.covariances, axis=0)

    def predict(self, X):
        y_pred = [self._predict_single(x) for x in X]
        return np.array(y_pred)

    def _predict_single(self, x):
        discriminant_scores = []

        for idx, c in enumerate(self.classes):
            mean = self.means[idx]
            prior = self.priors[idx]
            
            if self.case == 1:
                # g_i(x) = - ||x - mu_i||^2 / (2 * sigma^2) + ln(P(w_i))
                # Equivalent to Minimum Euclidean Distance if priors equal
                dist_sq = np.sum((x - mean) ** 2)
                score = -dist_sq / (2 * self.avg_variance) + np.log(prior)
            
            elif self.case == 2:
                # g_i(x) = -0.5 * (x - mu_i)^T * Sigma^-1 * (x - mu_i) + ln(P(w_i))
                cov_inv = np.linalg.inv(self.shared_covariance)
                diff = x - mean
                dist_mahal = diff.T @ cov_inv @ diff
                score = -0.5 * dist_mahal + np.log(prior)
                
            elif self.case == 3:
                # g_i(x) = -0.5 * (x - mu_i)^T * Sigma_i^-1 * (x - mu_i) - 0.5 * ln|Sigma_i| + ln(P(w_i))
                cov = self.covariances[idx]
                cov_inv = np.linalg.inv(cov)
                cov_det = np.linalg.det(cov)
                if cov_det <= 0:
                    cov_det = 1e-10 # Avoid log error
                
                diff = x - mean
                dist_mahal = diff.T @ cov_inv @ diff
                score = -0.5 * dist_mahal - 0.5 * np.log(cov_det) + np.log(prior)
            
            discriminant_scores.append(score)

        return self.classes[np.argmax(discriminant_scores)]
™*cascade0823file:///c:/Users/dell/proj/discriminant_analysis.py