# Natural Language Processing (NLP) with Python

A collection of hands-on Jupyter notebooks documenting my journey in Natural Language Processing (NLP), from basic text preprocessing to numerical feature extraction using Python, NLTK and Scikit-learn.

The repository focuses on understanding how raw, unstructured text is processed and converted into meaningful numerical representations that machine learning models can use.

## Topics Covered

- Tokenization
- Stemming and its types
- Lemmatization
- Stopword removal
- Parts of Speech (POS) tagging
- Named Entity Recognition (NER)
- Bag of Words (BoW)
- Binary Bag of Words
- Text cleaning using Regular Expressions

## Tech Stack

| Technology | Purpose |
|------------|---------|
| Python | Programming language |
| NLTK | Text preprocessing and linguistic analysis |
| Pandas | Dataset loading and manipulation |
| Scikit-learn | Text feature extraction |
| Regular Expressions | Text cleaning |
| Jupyter Notebook | Interactive development |
| SVGling | Named entity tree visualization |

## Repository Structure

| Notebook | Description |
|----------|-------------|
| [Tokenization.ipynb](Tokenization.ipynb) | Sentence and word tokenization |
| [Stemming_and_it_types_Text_Preprocessing.ipynb](Stemming_and_it_types_Text_Preprocessing.ipynb) | Comparison of Porter, Regexp and Snowball stemmers |
| [Lemmatization_Text_Preprocessing.ipynb](Lemmatization_Text_Preprocessing.ipynb) | Word normalization using WordNet |
| [Text_Preprocessing_stopwords_with_NLTK.ipynb](Text_Preprocessing_stopwords_with_NLTK.ipynb) | Stopword removal and text preprocessing |
| [Parts_of_Speech_Tagging.ipynb](Parts_of_Speech_Tagging.ipynb) | Grammatical classification of words |
| [Name-entity-recogintion.ipynb](Name-entity-recogintion.ipynb) | Named entity extraction and visualization |
| [Bag of words.ipynb](Bag%20of%20words.ipynb) | Binary Bag of Words implementation using SMS spam data |

## NLP Preprocessing Pipeline

```mermaid
flowchart TD
    A[Raw Text Dataset] --> B[Text Cleaning]
    B --> C[Lowercase Conversion]
    C --> D[Tokenization]
    D --> E[Stopword Removal]
    E --> F[Stemming or Lemmatization]
    F --> G[Processed Corpus]
    G --> H[Bag of Words]
    H --> I[Numerical Feature Matrix]
```

## 1. Tokenization

Tokenization breaks a paragraph into smaller units, such as sentences and words.

### Techniques Implemented

- Sentence Tokenization
- Word Tokenization
- WordPunct Tokenization
- Treebank Word Tokenization

```python
from nltk.tokenize import word_tokenize

text = "I am learning Natural Language Processing."

print(word_tokenize(text))
```

**Output**

```python
['I', 'am', 'learning', 'Natural', 'Language', 'Processing', '.']
```

## 2. Stemming

Stemming reduces words to a common base by removing prefixes or suffixes. The resulting stem may not be a valid dictionary word.

### Stemming Algorithms

| Algorithm | Description |
|-----------|-------------|
| Porter Stemmer | Uses predefined suffix removal rules |
| Regexp Stemmer | Uses custom regular expression patterns |
| Snowball Stemmer | Supports multiple languages and refined stemming rules |

```python
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

words = ["eating", "eats", "writing", "writes"]

for word in words:
    print(word, "->", stemmer.stem(word))
```

**Output**

```text
eating -> eat
eats -> eat
writing -> write
writes -> write
```

## 3. Lemmatization

Lemmatization converts words into their dictionary base forms using vocabulary and grammatical information.

```python
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()

print(lemmatizer.lemmatize("going", pos="v"))
```

**Output**

```text
go
```

### Stemming vs Lemmatization

| Feature | Stemming | Lemmatization |
|---------|----------|---------------|
| Approach | Rule-based word reduction | Dictionary-based normalization |
| Speed | Generally faster | Generally slower |
| Output | May produce incomplete words | Usually produces dictionary words |
| Grammatical information | Not required | Can use POS information |
| Example: going | go | go |
| Example: studies | studi | study |

## 4. Stopword Removal

Stopwords are frequently occurring words such as "the", "is", "and" and "are". Removing them can reduce the vocabulary size in certain NLP applications.

```python
from nltk.corpus import stopwords

stop_words = set(stopwords.words("english"))

sentence = "I am learning natural language processing"

filtered_words = [
    word for word in sentence.lower().split()
    if word not in stop_words
]

print(filtered_words)
```

**Output**

```python
['learning', 'natural', 'language', 'processing']
```

Stopword removal depends on the application. Words such as "not" can carry important information in sentiment analysis.

## 5. Parts of Speech Tagging

Parts of Speech (POS) tagging identifies the grammatical role of each word in a sentence.

```python
import nltk

text = "Taj Mahal is a Beautiful Monument"

tokens = nltk.word_tokenize(text)

print(nltk.pos_tag(tokens))
```

### Common POS Tags

| Tag | Meaning |
|-----|---------|
| NN | Noun |
| NNP | Proper noun |
| NNS | Plural noun |
| VB | Base form of verb |
| VBG | Verb ending in -ing |
| JJ | Adjective |
| RB | Adverb |
| DT | Determiner |
| PRP | Personal pronoun |

The notebook also demonstrates POS tagging using an excerpt from a speech by Dr. A. P. J. Abdul Kalam.

## 6. Named Entity Recognition (NER)

Named Entity Recognition identifies and classifies real-world entities within unstructured text.

### Entity Categories

- Person
- Organization
- Geographical location
- Facility
- Geo-political entity

```python
import nltk
import svgling

from IPython.display import display

sentence = "The Eiffel Tower is located in Paris, France."

words = nltk.word_tokenize(sentence)

tags = nltk.pos_tag(words)

tree = nltk.ne_chunk(tags)

display(svgling.draw_tree(tree))
```

The notebook demonstrates how to extract named entities and visualize their hierarchical structure using NLTK and SVGling.

## 7. Bag of Words (BoW)

Bag of Words is a feature extraction technique that converts text into numerical vectors based on the occurrence of words in a vocabulary.

This notebook applies the technique to an SMS spam dataset.

### Dataset Information

| Property | Details |
|----------|---------|
| Dataset | SMS Spam Collection |
| Total messages | 5,572 |
| Input column | message |
| Target column | label |
| Classes | ham, spam |
| Feature extraction | CountVectorizer |
| Maximum features | 100 |
| Binary encoding | Enabled |
| Output matrix shape | (5572, 100) |

### Step 1. Load the Dataset

```python
import pandas as pd

messages = pd.read_csv(
    "SpamClassifermaster/SMSSpamCollection.txt",
    sep="\t",
    names=["label", "message"]
)

messages.head()
```

### Step 2. Text Cleaning and Preprocessing

The preprocessing pipeline performs the following operations.

- Removes numbers and special characters.
- Converts text to lowercase.
- Splits messages into words.
- Removes English stopwords.
- Applies Porter Stemming.
- Creates a cleaned corpus.

The following implementation loads stopwords once to improve processing speed.

```python
import re

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

ps = PorterStemmer()

stop_words = set(stopwords.words("english"))

corpus = []

for text in messages["message"].fillna(""):

    review = re.sub("[^a-zA-Z]", " ", text)

    review = review.lower().split()

    review = [
        ps.stem(word)
        for word in review
        if word not in stop_words
    ]

    review = " ".join(review)

    corpus.append(review)
```

### Step 3. Feature Extraction

```python
from sklearn.feature_extraction.text import CountVectorizer

cv = CountVectorizer(
    max_features=100,
    binary=True
)

X = cv.fit_transform(corpus).toarray()

print(X.shape)
```

**Output**

```text
(5572, 100)
```

Each row represents an SMS message, and each column represents a selected vocabulary term.

### Understanding Binary Bag of Words

Consider the following three messages.

```text
Message 1: free money
Message 2: free free offer
Message 3: money offer
```

**Standard Bag of Words**

| Message | free | money | offer |
|---------|------|-------|-------|
| Message 1 | 1 | 1 | 0 |
| Message 2 | 2 | 0 | 1 |
| Message 3 | 0 | 1 | 1 |

**Binary Bag of Words**

| Message | free | money | offer |
|---------|------|-------|-------|
| Message 1 | 1 | 1 | 0 |
| Message 2 | 1 | 0 | 1 |
| Message 3 | 0 | 1 | 1 |

Binary Bag of Words records whether a word is present (1) or absent (0), regardless of how many times it appears.

### Limitations of Bag of Words

- Ignores word order.
- Does not capture contextual meaning.
- Can generate high-dimensional sparse matrices.
- Treats related words as separate features.
- Cannot directly capture semantic similarity.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Praveen23-kk/NLP-Examples.git

cd NLP-Examples
```

### 2. Create a Virtual Environment

```bash
conda create -n nlp-env python=3.11 -y

conda activate nlp-env
```

### 3. Install Dependencies

```bash
pip install nltk pandas scikit-learn jupyter svgling ipykernel
```

### 4. Download NLTK Resources

```python
import nltk

resources = [
    "punkt",
    "punkt_tab",
    "stopwords",
    "wordnet",
    "omw-1.4",
    "averaged_perceptron_tagger_eng",
    "maxent_ne_chunker_tab",
    "words"
]

for resource in resources:
    nltk.download(resource)
```

### 5. Configure the Dataset

Place the SMS dataset at the following location relative to the repository root.

```text
SpamClassifermaster/SMSSpamCollection.txt
```

Update the absolute Windows paths in the Bag of Words notebook to use the relative path shown above.

### 6. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the desired notebook and execute the cells sequentially. In the POS tagging notebook, import `nltk` before calling `nltk.sent_tokenize()`.

## Learning Progress

### Text Preprocessing

- [x] Tokenization
- [x] Porter Stemming
- [x] Regexp Stemming
- [x] Snowball Stemming
- [x] Lemmatization
- [x] Stopword Removal
- [x] Parts of Speech Tagging
- [x] Named Entity Recognition

### Feature Engineering

- [x] Bag of Words
- [x] Binary Bag of Words
- [ ] N-Grams
- [ ] TF-IDF
- [ ] Word2Vec
- [ ] Average Word2Vec
- [ ] FastText

### Machine Learning Applications

- [ ] SMS Spam Classification
- [ ] Sentiment Analysis
- [ ] Text Classification
- [ ] Document Similarity
- [ ] Model Evaluation and Comparison

### Advanced NLP

- [ ] Recurrent Neural Networks (RNN)
- [ ] Long Short-Term Memory (LSTM)
- [ ] Transformers
- [ ] BERT
- [ ] Sentence Embeddings
- [ ] Semantic Search
- [ ] Retrieval-Augmented Generation (RAG)

## Key Learnings

Through this repository, I am learning how to:

- Process unstructured text using Python.
- Understand the differences between stemming and lemmatization.
- Extract grammatical and linguistic information from text.
- Identify named entities in real-world sentences.
- Build reusable text preprocessing pipelines.
- Convert raw text into numerical feature vectors.
- Prepare textual data for machine learning applications.
- Optimize preprocessing code by avoiding repeated operations.

## References and Acknowledgements

- [Krish Naik – YouTube](https://www.youtube.com/@krishnaik06)
- [NLTK Documentation](https://www.nltk.org/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Pandas Documentation](https://pandas.pydata.org/)

These notebooks are part of my practical learning journey while following Krish Naik's NLP tutorials and experimenting with Python implementations.

## Author

**K. Praveen Kumar**

B.Tech Computer Engineering – Artificial Intelligence  
Marwadi University | Class of 2027

- [GitHub](https://github.com/Praveen23-kk)
- [LinkedIn](https://www.linkedin.com/in/k-praveen-kumar-6223aa280/)
- [Portfolio](https://praveen23-kk.github.io/portfolio-pinto/)

---

This repository will continue to grow as I explore classical NLP, deep learning, transformers and modern AI engineering applications.
