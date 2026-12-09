# NLP Examples

Hands-on Jupyter notebooks covering the first steps of text preprocessing in Natural Language Processing, built with NLTK. Each notebook is short, runs top to bottom, and shows the output of every technique so you can compare them side by side.

These notes were written while following the NLP series on Krish Naik's YouTube channel.

## Notebooks

| # | Notebook | Topic | What it covers |
|---|----------|-------|----------------|
| 1 | `Tokenization.ipynb` | Tokenization | Splitting a paragraph into sentences, and sentences into words |
| 2 | `Stemming_and_it_types_Text_Preprocessing.ipynb` | Stemming | Reducing words to their root form with three different stemmers |
| 3 | `Lemmatization_Text_Preprocessing.ipynb` | Lemmatization | Reducing words to real dictionary base forms with `WordNetLemmatizer` |
| 4 | `Text_Preprocessing_stopwords_with_NLTK.ipynb` | Stopword removal | Removing common words, then stemming or lemmatizing what's left: a full preprocessing pipeline |
| 5 | `Parts_of_Speech_Tagging.ipynb` | POS tagging | Labelling each word as a noun, verb, adjective and so on with `nltk.pos_tag` |
| 6 | `Name-entity-recogintion.ipynb` | Named entity recognition | Grouping tagged words into named entities (people, places, organisations) and drawing the chunk tree |

## 1. Tokenization

Tokenization breaks raw text into smaller units (tokens) that a model can work with.

| Technique | NLTK function | Behaviour |
|-----------|---------------|-----------|
| Sentence tokenization | `sent_tokenize` | Paragraph → list of sentences |
| Word tokenization | `word_tokenize` | Paragraph or sentence → words, with punctuation as separate tokens |
| Word-punct tokenization | `wordpunct_tokenize` | Splits on every punctuation character (e.g. `don't` → `don`, `'`, `t`) |
| Treebank tokenization | `TreebankWordTokenizer` | Penn Treebank rules; keeps mid-text full stops attached (`NLP.`) and only splits the final one |

```python
from nltk.tokenize import sent_tokenize, word_tokenize

corpus = "Hello Welcome to Praveen Kumar Learning NLP. Please Do be Consistent."
sent_tokenize(corpus)
# ['Hello Welcome to Praveen Kumar Learning NLP.', 'Please Do be Consistent.']

word_tokenize(corpus)
# ['Hello', 'Welcome', 'to', ..., 'NLP', '.', 'Please', ..., 'Consistent', '.']
```

## 2. Stemming

Stemming chops word endings to reach a common base form, so that `eating`, `eats` → `eat`. It is fast but rule-based, so the result is not always a real word.

| Stemmer | Notes |
|---------|-------|
| `PorterStemmer` | The classic algorithm. Good general results, but can produce odd stems (`fairly` → `fairli`) |
| `RegexpStemmer` | Removes suffixes that match a regular expression you supply, e.g. `'ing$|s$|e$|able$'` |
| `SnowballStemmer` | An improved Porter ("Porter2"), supports many languages and handles more cases (`fairly` → `fair`) |

| Word | Porter | Snowball |
|------|--------|----------|
| eating | eat | eat |
| programs | program | program |
| fairly | fairli | fair |
| sportingly | sportingli | sport |
| goes | goe | goe |

```python
from nltk.stem import PorterStemmer, RegexpStemmer, SnowballStemmer

PorterStemmer().stem("gaming")                            # 'game'
RegexpStemmer('ing$|s$|e$|able$', min=4).stem("working")   # 'work'
SnowballStemmer("english").stem("sportingly")              # 'sport'
```

Stemming can strip too much or too little (`goes` → `goe`). When you need real dictionary words, use lemmatization.

## 3. Lemmatization

Lemmatization reduces a word to its **lemma**, the real dictionary form, by looking it up in the WordNet lexical database. Unlike stemming, the output is always a valid word (`goes` → `go`, not `goe`).

`WordNetLemmatizer.lemmatize(word, pos)` takes an optional part-of-speech tag, which changes the result:

| `pos` | Meaning |
|-------|---------|
| `'n'` | Noun (default) |
| `'v'` | Verb |
| `'a'` | Adjective |
| `'r'` | Adverb |

| Word (`pos='v'`) | Lemma |
|------------------|-------|
| going | go |
| eating / eats | eat |
| writing / writes | write |
| programing / programs | program |

```python
import nltk
from nltk.stem import WordNetLemmatizer

nltk.download('wordnet')

lemmatizer = WordNetLemmatizer()
lemmatizer.lemmatize("going", pos='v')   # 'go'
lemmatizer.lemmatize("goes")             # 'go'
```

| | Stemming | Lemmatization |
|---|----------|---------------|
| Output | May not be a real word (`goe`, `fairli`) | Always a dictionary word (`go`) |
| How | Rule-based suffix stripping | Dictionary (WordNet) lookup + POS |
| Speed | Faster | Slower |
| Typical use | Search, quick text normalisation | Chatbots, Q&A, tasks where meaning matters |

## 4. Stopword removal

Stopwords are very common words (`the`, `is`, `and`, `of`, ...) that carry little meaning on their own. Removing them shrinks the vocabulary and lets a model focus on the informative words. NLTK ships a list of ~198 English stopwords in `stopwords.words('english')`.

The notebook runs a short history paragraph (the Treaty of Brest-Litovsk) through a full pipeline:

1. Split the paragraph into sentences with `sent_tokenize`
2. Split each sentence into words with `word_tokenize`
3. Drop every word found in the English stopword list
4. Normalise the remaining words with `PorterStemmer`, `SnowballStemmer` or `WordNetLemmatizer`
5. Join the words back into a sentence

```python
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords')
nltk.download('punkt_tab')

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

sentences = nltk.sent_tokenize(paragraph)
for i in range(len(sentences)):
    words = nltk.word_tokenize(sentences[i])
    words = [stemmer.stem(w) for w in words if w not in stop_words]
    sentences[i] = ' '.join(words)
```

Output (first sentence):

> treati brest-litovsk separ peac treati sign 3 march 1918 russia central power ( germani , austria-hungari , ottoman empir , bulgaria ) , russia withdraw world war .

**Tip:** build the stopword list into a `set` once, outside the loop. Calling `set(stopwords.words('english'))` for every word is slow.

## 5. Parts-of-speech (POS) tagging

POS tagging labels each word with its grammatical role. NLTK's `pos_tag` uses an averaged perceptron model and returns Penn Treebank tags.

```python
import nltk
nltk.download('averaged_perceptron_tagger_eng')

nltk.pos_tag(nltk.word_tokenize("Taj Mahal is a Beautiful Monument"))
# [('Taj', 'NNP'), ('Mahal', 'NNP'), ('is', 'VBZ'),
#  ('a', 'DT'), ('Beautiful', 'JJ'), ('Monument', 'NN')]
```

The notebook also tags every sentence of a speech by Dr. A. P. J. Abdul Kalam ("I have three visions for India") after removing stopwords.

Common tags:

| Tag | Meaning | Tag | Meaning |
|-----|---------|-----|---------|
| NN | Noun, singular | VB | Verb, base form |
| NNS | Noun, plural | VBD | Verb, past tense |
| NNP | Proper noun, singular | VBG | Verb, gerund / present participle |
| NNPS | Proper noun, plural | VBN | Verb, past participle |
| PRP | Personal pronoun | VBP | Verb, present, not 3rd person |
| JJ | Adjective | VBZ | Verb, present, 3rd person singular |
| JJR / JJS | Comparative / superlative adjective | RB | Adverb |
| DT | Determiner | IN | Preposition / subordinating conjunction |
| CD | Cardinal number | CC | Coordinating conjunction |

The notebook lists the full tag set. You can also print it with `nltk.help.upenn_tagset()`.

## 6. Named entity recognition (NER)

POS tagging labels single words. NER goes one step further and groups neighbouring words into **named entities** — a person, a place, an organisation — so that `Gustave Eiffel` is read as one PERSON rather than two proper nouns.

`nltk.ne_chunk` takes POS-tagged tokens and returns a tree: plain `(word, tag)` leaves for ordinary words, and a labelled subtree for every entity it finds. The pipeline is always the same three steps:

```python
import nltk

nltk.download('averaged_perceptron_tagger_eng')
nltk.download('maxent_ne_chunker_tab')
nltk.download('words')

sentence = ("The Eiffel Tower is a famous landmark located in Paris, France. "
            "It was built in 1889 and named after Gustave Eiffel. "
            "It is made of iron and stands 330 metres tall, including its antenna.")

words = nltk.word_tokenize(sentence)        # 1. tokenize
tags  = nltk.pos_tag(words)                 # 2. POS tag
tree  = nltk.ne_chunk(tags)                 # 3. chunk into entities
```

Entities found in that sentence:

| Entity | Label |
|--------|-------|
| Eiffel Tower | ORGANIZATION |
| Paris | GPE |
| France | GPE |
| Gustave Eiffel | PERSON |

`GPE` is a geo-political entity (a city, state or country). The classifier is statistical, so it does make mistakes — here it reads *Eiffel Tower* as an ORGANIZATION rather than a FACILITY.

Labels the chunker can produce: `PERSON`, `ORGANIZATION`, `GPE`, `LOCATION`, `FACILITY`, `GSP`.

### Drawing the tree

`tree.draw()` opens a Tkinter window. In a notebook that often fails outright — on this setup it raised:

```
ValueError: invalid literal for int() with base 10: '10c'
```

The fix is to render the tree inline as SVG with **svgling** instead:

```python
%pip install svgling

import svgling
from IPython.display import display

display(svgling.draw_tree(tree))
```

That draws the full chunk tree in the notebook output, with each entity as a labelled branch:

```
(S The/DT (ORGANIZATION Eiffel/NNP Tower/NNP) is/VBZ a/DT famous/JJ landmark/NN
   located/VBN in/IN (GPE Paris/NNP) ,/, (GPE France/NNP) ./. ...
   named/VBN after/IN (PERSON Gustave/NNP Eiffel/NNP) ./. ...)
```

## Getting started

### Requirements

- Python 3.8+
- Jupyter Notebook / JupyterLab, or Google Colab
- NLTK
- svgling (only for drawing the NER tree in notebook 6)

### Run locally

```bash
git clone https://github.com/Praveen23-kk/NLP-Examples.git
cd NLP-Examples
pip install nltk notebook svgling
jupyter notebook
```

Then download the NLTK data once (the notebooks do this for you):

```python
import nltk
nltk.download('punkt_tab')                       # tokenizers
nltk.download('wordnet')                         # lemmatizer
nltk.download('stopwords')                       # stopword lists
nltk.download('averaged_perceptron_tagger_eng')  # POS tagger
nltk.download('maxent_ne_chunker_tab')           # named entity chunker
nltk.download('words')                           # word list used by the chunker
```

### Run in Google Colab

Open any notebook on GitHub and replace `github.com` with `githubtocolab.com` in the URL, or upload the `.ipynb` file at [colab.research.google.com](https://colab.research.google.com). NLTK is already installed in Colab.

## Roadmap

- [x] Tokenization
- [x] Stemming
- [x] Lemmatization
- [x] Stopword removal
- [x] Parts-of-speech tagging
- [x] Named entity recognition
- [ ] Bag of Words, TF-IDF and Word2Vec

## Acknowledgements

- [NLTK documentation](https://www.nltk.org/)
- Krish Naik's YouTube channel for the NLP learning series