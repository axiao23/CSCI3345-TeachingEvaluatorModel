# Predicting Teaching Interaction Quality

CSCI3345 Machine Learning, Fall 2026  
Charles Ross, Audrey Xiao, Sydney Luciano

We used classroom interaction data to predict five teaching-quality ratings: Poor, Needs Improvement, Average, Good, and Excellent. We compared logistic regression, random forest, and two neural networks. Our TA also suggested trying linear regression with cutoffs because the labels are ordered.

## Data

The [Teaching Interaction Quality dataset](https://www.kaggle.com/datasets/colabsss/teaching-interaction-quality-dataset) contains 15,000 records from 200 teachers. We used 27 original features and added five ratios or rates to account for differences in session length. Time values that exceeded the session length were capped. ID columns were excluded from the model inputs.

| Split | Records | Teachers |
|---|---:|---:|
| Training | 10,699 | 143 |
| Validation | 2,150 | 28 |
| Test | 2,151 | 29 |

Teachers do not overlap between splits. Features are standardized inside each model pipeline using only the training portion of each fold.

## Models and evaluation

We used five-fold cross-validation grouped by teacher to choose settings, then selected the final classifier by validation macro-F1. Macro-F1 gives each class equal weight. We also report accuracy and MAE, where MAE measures how many rating levels a prediction is off by.

| Model | Settings tried |
|---|---|
| Logistic regression | C = 0.01, 0.1, 1, 10 |
| Random forest | 100 trees; maximum depth = 5, 10, unlimited |
| Simple neural network | 16 hidden units; L2 penalty = 0.001, 0.1 |
| MLP | 64 and 32 hidden units; L2 penalty = 0.001, 0.1 |

Both neural networks use Adam and early stopping. We also include a majority-class baseline and the checkpoint logistic regression. The checkpoint used balanced class weights; the tuned logistic regression did not, so the change in results is not due to regularization alone.

The notebook connects scaling and cross-validation to Lectures 6 and 7, regularization to Lecture 9, and the neural networks to Lecture 10. The regression experiment follows the least-squares model from Lecture 3.

## Results

The final experiment results are below.

| Model | Validation macro-F1 | Test macro-F1 | Test accuracy | Test MAE |
|---|---:|---:|---:|---:|
| Majority class | 0.0858 | 0.0877 | 0.2808 | 1.0000 |
| Checkpoint logistic regression | 0.7149 | 0.7239 | 0.7076 | 0.2952 |
| Logistic regression | 0.7191 | 0.7360 | 0.7211 | 0.2799 |
| Random forest | 0.7178 | 0.7261 | 0.7118 | 0.2892 |
| Simple neural network | 0.7129 | 0.7251 | 0.7113 | 0.2906 |
| MLP | 0.7166 | 0.7301 | 0.7141 | 0.2882 |
| Linear regression + cutoffs | 0.7245 | 0.7378 | 0.7225 | 0.2789 |

Logistic regression was our selected classifier. Its test macro-F1 was 0.7360, with a 95% teacher-bootstrap interval of 0.7200 to 0.7515. Linear regression with cutoffs scored slightly higher, but was treated as a separate experiment. The paired intervals do not show a clear difference between logistic regression and the regression experiment, random forest, or MLP.

The final classifier got 72.1% of test predictions right. Of its 600 mistakes, 598 were off by one rating level and two were off by two. Poor and Excellent had higher F1 scores than the three middle classes.

The notebook also includes feature checks, a learning curve, score-overlap plots, and accuracy by distance from a cutoff. Removing the overall interaction score or the five engineered features changed CV macro-F1 from 0.7276 to about 0.726. Other features seem to carry similar information, although this does not rule out overlap between how the inputs and labels were created.

For interpretation, we use SHAP for the final logistic regression model. The feature-importance bar chart averages absolute SHAP values across all five classes, while the beeswarm shows individual contributions for Excellent. These explain changes in model scores rather than predicted probabilities or cause and effect.

There are a few limits to these results. We do not know how the ratings were assigned, and the features are highly correlated. The test set had also appeared in the checkpoint, so it was not completely untouched throughout the project. The fitted-cutoff training score is not an independent CV estimate because the cutoffs were chosen on those same out-of-fold predictions. These results alone would not justify using the model to evaluate real teachers.

## Run

```bash
pip install -r requirements.txt
jupyter notebook final_experiments.ipynb
```

Run from the project folder with the original cleaned `data/train.csv`, `data/val.csv`, and `data/test.csv` files. The data splits are not bundled here. The notebook saves tables and figures as it runs.

The same code is also available as a Python script:

```bash
python final_experiments.py
```

Both versions keep the original plotting code, including the learning curve, score overlap, cutoff-distance accuracy, test comparison, confusion matrix, SHAP importance, and SHAP beeswarm. SHAP is included in the requirements. The saved CSVs keep the original rows and use four decimal places for scores.
