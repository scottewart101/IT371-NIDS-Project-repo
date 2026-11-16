# Presentation Script: Project Update II

Scott: slides 1–4 · Connor: slides 5–6 · Jordan: slides 7–10 · about 13–14 minutes

## Slide 1: Title (Scott)
Hi everyone. We're Jordan, Scott, and Connor, and this is our second update on our network intrusion detection system.

Last time we showed you the plan. Since then we've done the real data work. We explored NSL-KDD, finished preprocessing, picked our features, and trained a first baseline model. We'll take you through each piece, show the results, and finish with what we're testing next.
## Slide 2: Dataset Overview (Scott)
Quick refresher on the data. NSL-KDD comes from the Canadian Institute for Cybersecurity at the University of New Brunswick. It's a cleaned-up version of the older KDD Cup '99 set. Every row is one network connection from simulated Air Force traffic that DARPA generated back in 1998, and we pulled the files from a public GitHub mirror.

There are about 148,500 records. Roughly 126,000 are for training and 22,500 for testing, and each one has 41 features. Three are text: protocol, service, and connection flag. The other 38 are numbers, like bytes sent each way or how many connections hit the same host in the last two seconds.

Our target is a column we built called attack_class. The raw labels have dozens of attack names, so we grouped each one into normal, DoS, Probe, R2L, or U2R. We also checked both files for missing values and duplicate rows. There weren't any.
## Slide 3: Class Distribution and Imbalance (Scott)
The dark bars are training and the red bars are test.

First thing we noticed: the classes are badly unbalanced. Normal and DoS make up about 90% of training, and U2R has just 52 rows out of almost 126,000. A model could skip R2L and U2R completely and still hit around 99% accuracy. So accuracy alone won't cut it, and we track macro F1 and per-class recall.

Second, the test set has a different mix. R2L jumps from under 1% of training to about 12% of test, so the test leans on the classes we have the least data for.

Third, 17 attack types in the test file never show up in training. That's about 3,750 rows, or 16.6% of the test set. Those rows show whether the model generalizes or just memorizes.

If you compare this with Update I, the R2L and U2R test numbers moved a little. Finishing the label mapping put a few test-only attacks into different groups.
## Slide 4: Skew, Outliers and Correlations (Scott)
On the left is bytes sent per connection, split by class. We had to use a log scale because the raw numbers are wild. The median is 44 bytes and the max is about 1.38 billion. Under the standard IQR rule, almost 19% of destination-byte values count as outliers.

The box plot shows why we didn't throw those out. Most DoS connections send zero bytes, and R2L usually sends more than normal traffic. The extreme values are often the attack itself.

On the right, the error-rate features move together. Nine pairs correlate above 0.95. Serror rate and srv serror rate sit at 0.99, so keeping both gives the model the same information twice.

Now that we know what the data looks like, Connor's going to walk through how we cleaned it up.
## Slide 5: Data Preprocessing (Connor)
Thanks, Scott. These are our six preprocessing steps and the reason for each.

We started by mapping the raw attack names into five classes. That gives an analyst a label they can act on, and it pools the rare attacks so there are more examples to learn from.

Next we dropped two columns. num_outbound_cmds is zero in every row, so it tells the model nothing. Difficulty is a score the dataset authors added later. It isn't part of the traffic, and keeping it could leak hints about the answer.

We checked for missing values and duplicates and found none, so nothing needed filling in or deleting.

For outliers, we applied log of one plus x to the 14 most skewed byte and count columns. Big transfers are often the attack, so we shrink them instead of deleting them.

Then we one-hot encoded protocol, service, and flag, which takes us from 41 columns to 121. A plain number code would make the model think http is somehow bigger than ftp.

Last, we scaled everything to between zero and one. The scaler was fit on training data only, so nothing about the test set leaks into training.
## Slide 6: Feature Selection (Connor)
After encoding we had 121 columns, and we cut that to 107 in three steps.

We removed five near-duplicates, the pairs Scott showed that correlate above 0.95. One from each pair stayed and the other went.

Then we removed nine one-hot columns that almost never happen. They show up in fewer than 13 of the 126,000 training rows, which is too few to learn from.

Finally we ranked what was left with mutual information and chi-square. The two methods agreed on 10 of their top 15, so we trust the ranking. Source bytes is clearly the strongest single feature. For the baseline we kept all 107 and we'll use the ranking to test smaller sets later.

With the data ready, Jordan's going to show you the model and how it did.
## Slide 7: Model Architecture (Jordan)
Thanks, Connor. Here's the model as it stands.

The input is one connection turned into 107 numbers between zero and one: 32 numeric traffic features and 75 one-hot columns.

The baseline is logistic regression, which is what we committed to in Update I. With five classes it uses a softmax, so it scores each class and picks the top one. We trained a decision tree next to it as a reference, since our next models are tree-based.

The output is one of the five classes plus a probability for each. Anything other than normal raises an alert. Everything runs in Python with pandas, scikit-learn, matplotlib, and seaborn, in Google Colab, and the code lives on GitHub.
## Slide 8: Baseline Results (Jordan)
We tested two ways. Stratified five-fold cross-validation on the training set gave 99.1% accuracy. Then we trained on all of the training data and tested once on the official test file, and accuracy dropped to 75.4%.

Macro F1, which weights every class equally, came in at 0.53. And 7.2% of normal connections got flagged as attacks, so that's our false alarm rate.

The confusion matrix shows where it breaks. Normal, DoS, and Probe land between about 78% and 93% recall. R2L and U2R fall apart. The model catches under 5% of R2L and 7.5% of U2R, and nearly all the misses get called normal. You can see that in the bottom-left corner.

The decision tree lands in almost the same place: 76.1% accuracy, the same 0.53 macro F1, and the same weak spots. It does raise fewer false alarms. These are first-pass numbers with no tuning or class balancing yet.
## Slide 9: Findings and Next Steps (Jordan)
The baseline taught us three things.

Most of the drop comes from new attacks. The model gets about 85% right on attack types it saw in training and about 28% on the 17 it never saw.

R2L is close to invisible right now. About 95% of R2L attacks get labeled normal. These are things like password guessing, and one connection looks a lot like an ordinary login.

And the 99% cross-validation score is misleading, because it only tests attacks the model already knows. The test-set score is the one we trust.

Next we're sticking with the models from Update I. Random Forest is the primary model, XGBoost is the comparison, and a small neural network checks whether deep learning finds anything the trees miss. Our stretch goal is Isolation Forest, aimed at those 17 unseen attacks. We'll add class weights and SMOTE for R2L and U2R, tune with cross-validation, and judge every model against this baseline on macro F1, per-class recall, and false alarm rate.
## Slide 10: References (Jordan)
These are our sources, along with the link to our GitHub repo. The notebook, the original data, and the preprocessed data are all ready if you'd like us to run anything live. Thanks for listening. We're happy to take questions.
