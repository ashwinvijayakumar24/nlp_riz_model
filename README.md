# Riz Test scoring for Bollywood films

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An NLP pipeline that scores film subtitles for stereotyped portrayals of Muslims.
It covers 60 Bollywood films from 2004 to 2023, three per year, and compares films
released before and after 2014, the year Narendra Modi took office.

The scoring follows the [Riz Test](https://www.riztest.com/), which asks five
questions about how a film portrays Muslim characters, much as the Bechdel test
does for women. The five dimensions here are terrorism, anger, superstition,
threat to Western values, and misogyny.

## Results

| Films compared | Mean score before 2014 | Mean score from 2014 on | t-test |
|---|---|---|---|
| All 60 | 1.17 (n=30) | 1.53 (n=30) | p = 0.006 |
| 43 with a matched Muslim character | 1.39 (n=17) | 1.61 (n=26) | p = 0.17 |

Scores run from 0 to 5. Across all 60 films, the average is about 31% higher from
2014 on. Part of that gap comes from missing data: 17 films have no cast list, so
one of the three signals is zero for them, and 13 of those films are from before
2014. Without them, the difference is smaller and no longer statistically
significant. I read the result as suggestive, not settled.

![Six plots of the scores: trend by year, distribution, before and after 2014, flags per dimension, sentiment near Muslim characters, and a heatmap by dimension](riz_analysis_visualization.png)

Scores for each film are in
[final_riz_test_results_hybrid.csv](final_riz_test_results_hybrid.csv).

## How it works

Each film gets a score per dimension, which is a weighted sum of three signals:

| Signal | Weight | What it measures |
|---|---|---|
| Zero-shot classification (BART-MNLI) | 0.5 | How well five samples of the script match a description of the dimension |
| Keywords (TF-IDF) | 0.3 | How prominent a short list of words is in the script |
| Sentiment (DistilBERT) | 0.2 | The share of passages near Muslim characters' names that read as negative |

Muslim characters are found by matching IMDb cast lists against a list of names.
The film's score is the sum over the five dimensions.
[docs/methodology.md](docs/methodology.md) has the details and known problems.

## Run it

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm

python analyze_results.py       # statistics and plots from the committed scores
python check_missing_cast.py    # the second row of the results table
python run_hybrid_pipeline.py   # rescore every film; overwrites the results CSV
```

The last command downloads both models from Hugging Face. It uses a GPU if one is
available, and `--quick` samples less text per film.

## Layout

| Path | Purpose |
|---|---|
| `run_hybrid_pipeline.py` | Scores the films |
| `analyze_results.py`, `check_missing_cast.py` | Statistics and plots |
| `parse_subtitles.py` | Builds `final_structured_dialogues.csv` from `subtitles/` |
| `get_movie_cast.py` | Fetches cast lists from IMDb. Its film list is commented out, so running it as is overwrites `movie_characters.csv` with an empty file |
| `clean_muslim_names.ipynb`, `movie_muslim_check.ipynb` | Build and check the name list |
| `nlp_riz_score_hybrid.ipynb`, `stat_testing.ipynb`, `riz_analysis.R` | Earlier versions, kept for reference |

## Limits

- The scores have not been checked against human ratings.
- Only the sentiment signal looks at Muslim characters. The other two, 80% of the
  weight, describe the film as a whole, so a violent film can score high without
  any such characters.
- The input is English subtitles of mostly Hindi and Urdu dialogue, so tone can be
  lost in translation.
- Sixty hand-picked films cannot show why portrayals changed, or speak for the
  whole industry.

## Data and license

The code is under the [MIT License](LICENSE). The license does not cover the film
subtitles, the dialogue file built from them, the IMDb cast data, or the name
lists, which belong to their respective owners.
