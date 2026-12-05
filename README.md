# NLP Examples

Hands-on Jupyter notebooks covering the first steps of **text preprocessing in Natural Language Processing**, built with [NLTK](https://www.nltk.org/). Each notebook is short, runs top to bottom, and shows the output of every technique so you can compare them side by side.

These notes were written while following the NLP series on Krish Naik's YouTube channel.

## Notebooks

| Notebook | Topic | What it covers |
|---|---|---|
| [`Tokenization.ipynb`](Tokenization.ipynb) | Tokenization | Splitting a paragraph into sentences, and sentences into words |
| [`Stemming_and_it_types_Text_Preprocessing.ipynb`](Stemming_and_it_types_Text_Preprocessing.ipynb) | Stemming | Reducing words to their root form with three different stemmers |
| [`Lemmatization_Text_Preprocessing.ipynb`](Lemmatization_Text_Preprocessing.ipynb) | Lemmatization | Reducing words to real dictionary base forms with `WordNetLemmatizer` |

### 1. Tokenization

Tokenization breaks raw text into smaller units (tokens) that a model can work with.

| Technique | NLTK function | Behaviour |
|---|---|---|
| Sentence tokenization | `sent_tokenize` | Paragraph → list of sentences |
| Word tokenization | `word_tokenize` | Paragraph or sentence → words, with punctuation as separate tokens |
| Word-punct tokenization | `wordpunct_tokenize` | Splits on every punctuation character (e.g. `don't` → `don`, `'`, `t`) |
| Treebank tokenization | `TreebankWordTokenizer` | Penn Treebank rules; keeps mid-text full stops attached (`NLP.`) and only splits the final one |

Example:

```python
from nltk.tokenize import sent_tokenize, word_tokenize

corpus = "Hello Welcome to Praveen Kumar Learning NLP. Please Do be Consistent."
sent_tokenize(corpus)
# ['Hello Welcome to Praveen Kumar Learning NLP.', 'Please Do be Consistent.']

word_tokenize(corpus)
# ['Hello', 'Welcome', 'to', ..., 'NLP', '.', 'Please', ..., 'Consistent', '.']
```

### 2. Stemming

Stemming chops word endings to reach a common base form, so that `eating`, `eats` → `eat`. It is fast but rule-based, so the result is not always a real word.

| Stemmer | Notes |
|---|---|
| `PorterStemmer` | The classic algorithm. Good general results, but can produce odd stems (`fairly` → `fairli`) |
| `RegexpStemmer` | Removes suffixes that match a regular expression you supply, e.g. `'ing$\|s$\|e$\|able$'` |
| `SnowballStemmer` | An improved Porter ("Porter2"), supports many languages and handles more cases (`fairly` → `fair`) |

Comparison from the notebook:

| Word | Porter | Snowball |
|---|---|---|
| eating | eat | eat |
| programs | program | program |
| fairly | fairli | fair |
| sportingly | sportingli | sport |
| goes | goe | goe |

Example:

```python
from nltk.stem import PorterStemmer, RegexpStemmer, SnowballStemmer

PorterStemmer().stem("gaming")                                 # 'game'
RegexpStemmer('ing$|s$|e$|able$', min=4).stem("working")       # 'work'
SnowballStemmer("english").stem("sportingly")                  # 'sport'
```

> Stemming can strip too much or too little (`goes` → `goe`). When you need real dictionary words, use **lemmatization** (next section).

### 3. Lemmatization

Lemmatization reduces a word to its **lemma**, the real dictionary form, by looking it up in the WordNet lexical database. Unlike stemming, the output is always a valid word (`goes` → `go`, not `goe`).

`WordNetLemmatizer.lemmatize(word, pos)` takes an optional part-of-speech tag, which changes the result:

| `pos` | Meaning |
|---|---|
| `'n'` | Noun (default) |
| `'v'` | Verb |
| `'a'` | Adjective |
| `'r'` | Adverb |

Results from the notebook (`pos='v'`):

| Word | Lemma |
|---|---|
| going | go |
| eating | eat |
| eats | eat |
| writing | write |
| writes | write |
| programing | program |
| programs | program |

Words that are already a base form in WordNet stay as they are (`fairly` → `fairly`, `sportingly` → `sportingly`).

Example:

```python
import nltk
from nltk.stem import WordNetLemmatizer

nltk.download('wordnet')

lemmatizer = WordNetLemmatizer()
lemmatizer.lemmatize("going", pos='v')   # 'go'
lemmatizer.lemmatize("goes")             # 'go'
```

**Stemming vs lemmatization**

| | Stemming | Lemmatization |
|---|---|---|
| Output | May not be a real word (`goe`, `fairli`) | Always a dictionary word (`go`) |
| How | Rule-based suffix stripping | Dictionary (WordNet) lookup + POS |
| Speed | Faster | Slower |
| Typical use | Search, quick text normalisation | Chatbots, Q&A, tasks where meaning matters |

## Getting started

### Requirements

- Python 3.8+
- Jupyter Notebook / JupyterLab, or Google Colab
- NLTK

### Run locally

```bash
git clone https://github.com/Praveen23-kk/NLP-Examples.git
cd NLP-Examples
pip install nltk notebook
jupyter notebook
```

Then download the NLTK data once (the notebooks do this for you):

```python
import nltk
nltk.download('punkt_tab')   # tokenizers
nltk.download('wordnet')     # lemmatizer
```

### Run in Google Colab

Open any notebook on GitHub and replace `github.com` with `githubtocolab.com` in the URL, or upload the `.ipynb` file at [colab.research.google.com](https://colab.research.google.com/). NLTK is already installed in Colab.

## Roadmap

Planned next topics in the preprocessing series:

- [x] Tokenization
- [x] Stemming
- [x] Lemmatization
- [ ] Stopword removal
- [ ] Parts-of-speech tagging
- [ ] Named entity recognition
- [ ] Bag of Words, TF-IDF and Word2Vec

## Acknowledgements

- [NLTK](https://www.nltk.org/) documentation
- Krish Naik's YouTube channel for the NLP learning series
