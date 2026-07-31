¿"import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import re

class TextPreprocessor:
    def __init__(self, categories=None, n_components=50, use_mock_data=False):
        self.categories = categories or [
            'sci.space', 'comp.graphics', 'rec.sport.baseball', 'talk.politics.guns'
        ]
        self.n_components = n_components
        self.use_mock_data = use_mock_data
        self.vectorizer = TfidfVectorizer(max_features=2000) # Limit features before PCA
        self.pca = PCA(n_components=self.n_components)
        self.stemmer = PorterStemmer()
        if not self.use_mock_data:
            self._download_nltk_resources()
            self.stop_words = set(stopwords.words('english'))
        else:
            self.stop_words = set(['the', 'a', 'an', 'in', 'on', 'at']) # Minimal mock stopwords

    def _download_nltk_resources(self):
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')

    def load_data(self):
        if self.use_mock_data:
            print("Generating mock data...")
            # Generate random text data
            n_samples = 200
            data = []
            target = []
            vocab = ["space", "graphics", "baseball", "guns", "computer", "orbit", "homerun", "amendment"]
            for i in range(n_samples):
                category = np.random.randint(0, len(self.categories))
                target.append(category)
                # Generate pseudo-random text based on category
                words = np.random.choice(vocab, size=50)
                # Add some category specific words to make it learnable
                if category == 0: words = np.append(words, ["space", "orbit"] * 5)
                elif category == 1: words = np.append(words, ["graphics", "computer"] * 5)
                elif category == 2: words = np.append(words, ["baseball", "homerun"] * 5)
                elif category == 3: words = np.append(words, ["guns", "amendment"] * 5)
                np.random.shuffle(words)
                data.append(" ".join(words))
            return data, np.array(target), self.categories

        print("Loading 20 Newsgroups data...")
        dataset = fetch_20newsgroups(subset='all', categories=self.categories, 
                                     shuffle=True, random_state=42, remove=('headers', 'footers', 'quotes'))
        return dataset.data, dataset.target, dataset.target_names

    def clean_text(self, text):
        # Remove non-alphabetic characters and lowercase
        text = re.sub(r'[^a-zA-Z\s]', '', text).lower()
        # Tokenize and remove stopwords & stem
        words = text.split()
        cleaned_words = [self.stemmer.stem(w) for w in words if w not in self.stop_words and len(w) > 2]
        return ' '.join(cleaned_words)

    def preprocess(self, data):
        print("Cleaning text data...")
        cleaned_data = []
        for i, doc in enumerate(data):
            if i % 100 == 0:
                print(f"Processing document {i}/{len(data)}")
            cleaned_data.append(self.clean_text(doc))
        return cleaned_data

    def extract_features(self, cleaned_data, fit=True):
        print("Extracting TF-IDF features...")
        if fit:
            tfidf_matrix = self.vectorizer.fit_transform(cleaned_data)
        else:
            tfidf_matrix = self.vectorizer.transform(cleaned_data)
        return tfidf_matrix.toarray()

    def reduce_dimensions(self, features, fit=True):
        print(f"Reducing dimensions to {self.n_components} components using PCA...")
        if fit:
            reduced_features = self.pca.fit_transform(features)
        else:
            reduced_features = self.pca.transform(features)
        return reduced_features

    def get_pipeline(self):
        # Helper to run full pipeline
        data, target, target_names = self.load_data()
        cleaned_data = self.preprocess(data)
        features = self.extract_features(cleaned_data, fit=True)
        reduced_features = self.reduce_dimensions(features, fit=True)
        return reduced_features, target, target_names
Û *cascade08Ûğ*cascade08ğª *cascade08ªÖ*cascade08Ö˜ *cascade08˜À*cascade08Àá *cascade08áã*cascade08ãë *cascade08ëí*cascade08í  *cascade08 ‘*cascade08‘Ú	 *cascade08Ú	à*cascade08àí *cascade08íø*cascade08øù *cascade08ù*cascade08‚ *cascade08‚†*cascade08†ˆ *cascade08ˆŠ*cascade08Š‹ *cascade08‹*cascade08 *cascade08*cascade08‘ *cascade08‘”*cascade08”• *cascade08•˜*cascade08˜™ *cascade08™¥*cascade08¥¦ *cascade08¦Ç*cascade08ÇÈ *cascade08ÈØ*cascade08ØÜ *cascade08Üá*cascade08áâ *cascade08âã*cascade08ãä *cascade08äé*cascade08éê *cascade08êú*cascade08úû *cascade08û‰*cascade08‰ *cascade08ª*cascade08ª¿" *cascade0820file:///c:/Users/dell/proj/data_preprocessing.py