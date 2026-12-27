# Tweet Sentiment Classification

Can simple, classic machine learning models tell whether a tweet is negative, neutral or positive, and what do they get wrong? This project compares **Multinomial Naive Bayes, logistic regression and a linear support vector machine** on the TweetEval sentiment dataset, from data preparation to a single final test and a detailed error analysis.

[Open the Python notebook](TweetEval_Sentiment_Analysis_NBC.ipynb)

**Tools:** Python, scikit-learn, pandas, NumPy, SciPy, Matplotlib, Hugging Face Datasets, Google Colab

**Techniques:** text cleaning and tokenisation, bag-of-words and TF-IDF features, hyperparameter search, bootstrap confidence intervals, McNemar tests, error analysis, model interpretation

## Results

| Model | Validation macro recall | Test macro recall | Test macro F1 | Test accuracy |
| --- | ---: | ---: | ---: | ---: |
| Multinomial Naive Bayes | 0.6371 | **0.6072** | **0.5966** | 0.5988 |
| Logistic regression | **0.6461** | 0.5684 | 0.5699 | **0.6062** |
| Linear SVM | 0.6421 | 0.5747 | 0.5730 | 0.5959 |
| Training-majority baseline (always neutral) | 0.3333 | 0.3333 | 0.2172 | 0.4833 |

Macro recall is the main metric, as in the TweetEval benchmark. It gives each class the same weight, so a model cannot score well by favouring the most common class.

## Key takeaways

- **The best model on validation was not the best on the test set.** Logistic regression led on validation, but Naive Bayes had the highest test macro recall. Its lead over both other models is reliable (the 95% paired bootstrap intervals exclude zero).
- **The test data looks different from the training data.** Negative tweets make up 15.6% of the training set but 32.3% of the test set. Logistic regression and the SVM predicted "neutral" too often and lost the most.
- **Accuracy hides this.** Logistic regression has the highest accuracy, yet it finds only 34% of the negative tweets. Naive Bayes finds 66%.
- **Word counts have a limit.** All three models are wrong on the same 21.3% of test tweets.

![Recall for each class on the test set](assets/per_class_recall.png)

*Recall for each class on the test set.*

![Validation and test macro recall](assets/validation_vs_test.png)

*Macro recall on validation compared with the test set.*

## How it works

1. **Data preparation.** Load the official splits (45,615 training, 2,000 validation and 12,284 test tweets), repair and tokenise the text, and check for duplicates, conflicting labels and differences between splits.
2. **Features.** Build four feature sets: counts or TF-IDF, each with unigrams or unigrams plus bigrams. Each vectoriser is fitted on the training split only.
3. **Model selection.** Try 88 configurations (64 Naive Bayes, 12 logistic regression, 12 SVM). Pick one per model by validation macro recall, with macro F1 to break ties.
4. **Final test.** Freeze the models and the evaluation plan, then evaluate once on the test split.
5. **Analysis.** Check whether the differences are real, study errors by tweet type (negation, emoji, short tweets and so on), review 36 errors by hand and look at which words drive each prediction.

## Limitations

- Bag-of-words features ignore most word order and context, so sarcasm, mixed opinions and implied sentiment are hard to catch.
- Naive Bayes had a larger search (64 configurations) than the other two models (12 each).
- The test set was kept as published, including some duplicate tweets and tweets with conflicting labels.
- No neural or transformer model was tested, so this does not show how far these results are from more modern methods.

## Run in Google Colab

1. Open the notebook in Google Colab with a CPU runtime. Run the first code cell to install the pinned packages. Restart the runtime if Colab prompts you.
2. Run **Part 1 (Steps 1–15)** with `USE_GOOGLE_DRIVE = True` in Step 2 and authorise Google Drive when prompted. This saves the prepared data and fitted vectorisers in `MyDrive/TweetEval/TweetEval_Prepared/`.
3. Run **Part 2 (Steps 16–39)** to train the candidate models, select one configuration per method on validation, and save `TweetEval_ThreeMethods_Models.zip` in `MyDrive/TweetEval/`.
4. Run **Part 3 (Steps 40–52)** in the same session to evaluate the three selected models on the test split. The final ZIP `MyDrive/TweetEval/TweetEval_Evaluation_Results.zip` contains the tables, plots and error analyses.

## Dataset

The notebook uses the `sentiment` subset of [`cardiffnlp/tweet_eval`](https://huggingface.co/datasets/cardiffnlp/tweet_eval) at revision `b3a375baf0f409c77e6bc7aa35102b7b3534f8be`. The notebook output shows example tweets from this public dataset, and some contain offensive language.

## Notes

This was a university group project. After the original run, folder names and descriptive text in the notebook were tidied up. The model code, scores and plots are unchanged.

## References

- Barbieri et al. (2020), [TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification](https://aclanthology.org/2020.findings-emnlp.148/). Introduced the dataset and its evaluation metric.
- Pang et al. (2002), [Thumbs up? Sentiment Classification using Machine Learning Techniques](https://aclanthology.org/W02-1011/). Compared Naive Bayes, maximum entropy and support vector machines for sentiment classification.
