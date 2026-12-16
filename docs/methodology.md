# Methodology

This describes what `run_hybrid_pipeline.py` does. The committed results file has
the columns that script writes.

## Inputs

| File | Contents | Made by |
|---|---|---|
| `final_structured_dialogues.csv` | 123,429 subtitle lines from 60 films, three per year from 2004 to 2023 | `parse_subtitles.py` |
| `movie_characters.csv` | 1,000 rows of film, year, actor and character, up to ten per film | `get_movie_cast.py`, from IMDb |
| `muslim_names.csv` | 4,730 names, some repeated | `clean_muslim_names.ipynb`, from the lists in `muslim_names/` |

The pipeline drops repeated lines within a film and joins the rest into one
script. The keyword step uses a lowercased, lemmatized copy without stop words.
The two model steps use the original text.

## Three signals

**Keywords (weight 0.3).** Each of the five dimensions has a short word list. The
signal is the sum of the TF-IDF weights of those words in the film, divided by the
highest value any film reached for that dimension. TF-IDF weights a word by how
often it appears in one script and how rare it is across the others.

**Zero-shot classification (weight 0.5).** `facebook/bart-large-mnli` scores text
against labels it was not trained on. The pipeline takes five evenly spaced
chunks of 1,000 characters per film (three with `--quick`), scores each chunk
against the five labels below, and averages.

| Dimension | Label |
|---|---|
| Terrorism | terrorism, violence, extremism |
| Anger | anger, aggression, rage |
| Superstition | superstition, religious backwardness |
| Threat to Western | threat to society, fundamentalism |
| Misogyny | misogyny, gender oppression |

**Sentiment near Muslim characters (weight 0.2).** A character counts as Muslim if
any word of their name is in `muslim_names.csv`. For each one, the pipeline finds
the first word of the name in the script and takes 150 characters on either side,
up to 20 passages per film (10 with `--quick`).
`distilbert-base-uncased-finetuned-sst-2-english` labels each passage, and the
signal is the share labelled negative. It is the same for all five dimensions.

## Scores

```
dimension score = 0.3 * keyword + 0.5 * zero_shot + 0.2 * negative_share
```

- **Weighted Riz score:** the sum of the five dimension scores, from 0 to 5.
- **Binary Riz score:** the number of dimensions scoring above 0.3.

I chose the weights and the threshold by hand. They were not fitted to labelled data.

## Known problems

- **Missing cast data.** 17 of the 60 films have no rows in `movie_characters.csv`
  under the same title, so their sentiment signal is 0. Thirteen of them were
  released before 2014, which widens the pre/post difference.
  `check_missing_cast.py` measures this.
- **Most of the score is about the whole film.** The keyword and zero-shot signals
  do not look at who is speaking or being described. A violent film with no Muslim
  characters can still score high.
- **Some keywords can never match.** The vectorizer splits text into single words,
  so phrases such as "honor killing" and "sharia law" are ignored. No keyword for
  the "threat to Western" dimension matches any script. Lemmatization also
  changes words such as "yelled" before they are compared.
- **Name matching is rough.** Some names in the list are not specific to Muslims.
  If a character is listed with a title, such as "Inspector Razia Khan", the
  search looks for the title instead of the name.
- **The text is translated.** The scripts are English subtitles of Hindi and Urdu
  dialogue, and some are second-hand translations. Both models were trained mainly
  on English.
- **No human labels.** Nothing here compares the scores with manual ratings.

## Earlier keyword-only version

The first version counted a dimension as present if any of its keywords appeared.
Its mean score rose from 0.73 before 2014 to 1.30 from 2014 on (t-test, p = 0.005).
The output is saved in `stat_testing.ipynb`, and `riz_analysis.R` plots the same
scores. The CSV that notebook reads, `final_riz_test_results.csv`, was not
committed, so it cannot be rerun as is.

`nlp_riz_score_hybrid.ipynb` is the prototype of the current pipeline. It uses
longer keyword lists and labels than the script, and its saved run stops with an
error at the sentiment step. Use the script instead.

## References

- The Riz Test: https://www.riztest.com/
- BART: Lewis et al., https://arxiv.org/abs/1910.13461
- DistilBERT: Sanh et al., https://arxiv.org/abs/1910.01108
