# Movie Recommendation System NLP

Type in a movie you like and get 10 similar ones. It compares the text that describes each movie (plot overview, genres and tagline), so it needs no user ratings or watch history.

**Live app:** https://kartikmatade-movie-recommendation-nlp-app-0hzioz.streamlit.app/

The frontend runs on Streamlit and the backend is deployed on Render. The first request can be slow while the server wakes up.

## Data

I used `movies_metadata.csv` (The Movies Dataset): 45,466 rows and 24 columns.

I kept `title`, `overview`, `genres`, `tagline`, `vote_average` and `popularity`. The last two are saved but not used for recommendations yet.

## What I did

1. Removed duplicate rows.
2. Filled missing overviews and taglines with empty text.
3. Pulled the genre names out of the stored list of dictionaries.
4. Joined overview, genres and tagline into one `tags` column.
5. Cleaned the text: lowercase, removed punctuation and numbers, removed stopwords, lemmatized with NLTK.
6. Converted the text to vectors with TF-IDF (50,000 features, single words and word pairs).
7. For a chosen movie, calculated cosine similarity against every movie and returned the 10 closest.

## What I found

- A lot of text is missing. 25,039 rows had no tagline and 954 had no overview, so some movies have very little to compare.
- The final TF-IDF matrix is 45,447 x 50,000, but it is very sparse (about 34 non-zero values per movie).
- Results are mixed. For *Avatar*, the list includes *Avatar 2*, but also *The Three Musketeers*, which is not an obvious match.

## What I learned

- Cleaning and combining text took more thought than the similarity step.
- TF-IDF gives more weight to words that are distinctive for a movie than to words found everywhere.
- It matches words, not meaning. Two similar stories described differently can be missed.
- Cosine similarity can be calculated for one movie at a time, so I don't need to store a huge movie-to-movie matrix.

## Limitations
- Titles must match exactly.
- Movies that share a title are not handled well.

## Next steps

- Add cast, director and keywords.
- Use rating and popularity to re-rank results.
- Suggest close titles when there is a typo.
- Try sentence embeddings and compare them with TF-IDF.

## Run the notebook

```bash
pip install numpy pandas scikit-learn nltk matplotlib seaborn jupyter
jupyter notebook MovieRecommendation.ipynb
```

Put `movies_metadata.csv` in the same folder. Running all cells creates `tfidf_matrix.pkl`, `indices.pkl`, `df.pkl` and `tfidf.pkl`, which the app uses.

## Author

Kartik Matade ([GitHub](https://github.com/KartikMatade))
