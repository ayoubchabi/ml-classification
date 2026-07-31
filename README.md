# ML Classification from Scratch

From-scratch implementations of machine learning classifiers on the 20 Newsgroups dataset. No sklearn for core algorithms — pure NumPy.

## Features

- **Neural Network**: Backpropagation with momentum, Xavier initialization, early stopping
- **Discriminant Analysis**: 3 cases (Euclidean, Mahalanobis, Quadratic)
- **Naive Bayes**: Log-likelihood Gaussian classifier
- **TF-IDF + PCA**: Custom preprocessing pipeline

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

## Project Structure

```
ml-classification/
├── neural_network.py        # Neural network from scratch
├── discriminant_analysis.py # 3 cases of discriminant analysis
├── bayesian_classifier.py   # Naive Bayes classifier
├── data_preprocessing.py    # TF-IDF + PCA pipeline
├── main.py                  # Run all classifiers
└── requirements.txt
```

## Technologies

- Python 3.9+
- NumPy (matrix operations)
- scikit-learn (dataset only)
- matplotlib (visualization)

## Results

| Classifier | Accuracy | Notes |
|------------|----------|-------|
| Neural Network | ~85% | With early stopping |
| Discriminant (Quadratic) | ~82% | Best discriminant case |
| Naive Bayes | ~78% | Fastest training |

## What I Learned

- Implemented backpropagation from scratch
- Understood the math behind discriminant analysis
- Learned importance of feature scaling and PCA
- Practiced proper train/test splitting

## License

Educational use - Master F3I Machine Learning Course