English | [Français](README.fr.md)

# Bank fraud detection (hackathon)

Project from a hackathon at EFREI Paris. The goal was to spot fraudulent card transactions, then present the results in a Streamlit dashboard.

## The data

- 210,000 card transactions from 2016 to 2018 for training, with 56 features
- only 315 of them are frauds (0.15%), so the classes are very unbalanced
- 90,000 transactions from 2019 to predict

Each transaction has info on the payment itself (amount, time, chip / swipe / online), the merchant, the customer (credit score, income, age, credit limit) and any errors (wrong PIN, wrong CVV, insufficient balance).

## What I did

I added features describing how each card is normally used: number of transactions, rolling mean and standard deviation of the amounts, amount compared with the credit limit. Then I trained a LightGBM model.

For validation I split by customer (`GroupShuffleSplit`), so the model is always tested on customers it has never seen. It's stricter than a random split but closer to real life.

## Results

On the validation set the model reaches a ROC-AUC of 0.67 and catches 35 of the 76 frauds (46% recall). Precision is low, which is normal with 0.15% of frauds: a score like this is more useful to decide which transactions to check first than to block payments automatically.

The features that matter most are the number of transactions on the card, the credit score and the rolling mean of the amounts.

## The dashboard

`app.py` has four pages: an overview of the data, an analysis of the transactions (amounts, hours, payment type, errors), the model's performance (metrics, confusion matrix, feature importance) and the predictions on 2019, with the submission file to download.

```bash
pip install -r requirements.txt
streamlit run app.py
```

The transaction files (`train_enriched.csv` and `eval_enriched.csv`, about 100 MB) are not in the repo.

Built with Python, pandas, LightGBM, scikit-learn, Streamlit and Plotly.
