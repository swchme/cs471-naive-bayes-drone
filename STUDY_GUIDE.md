# Study Guide: Oral Defense

These are short answers to questions likely to come up in the individual technical
defense. All numbers come from `final_results.txt`.

## The algorithm
**What does Naive Bayes compute?**
For each class it computes P(class | features), which is proportional to
P(class) × P(f₁ | class) × … × P(f₆ | class). It picks the class with the
largest value. If that largest posterior is below 0.70, it outputs "unable to
identify".

**What is "naive" about it?**
It assumes the features are independent once you know the class, so their
likelihoods multiply. That isn't true here: blue = 1 − red − green, and aspect =
width / height. The same evidence gets counted two or three times, which makes the
model over-confident.

**What does training actually store?**
Gaussian model: 3 priors, plus a mean and a variance for each of 6 features in each
of 3 classes. That's 39 numbers in total. Discretized model: the bin edges, plus a
smoothed count for each (class, feature, bin).

**How are continuous features handled?** (This was the instructor's feedback.)
I used two methods and compared them:
1. **Gaussian:** fit a bell curve per class and feature.
2. **Discretized:** cut each feature into 10 equal-frequency bins learned on the
   training data, then use counts with Laplace smoothing:
   (count + 1) / (n_class + bins).

The discretized model was better: 70.3% vs 66.5% (McNemar p ≈ 1e-36). Bins can
represent skewed or multi-peaked distributions, which a bell curve cannot.

**Why logs, and what is log-sum-exp?**
Multiplying many small numbers can round to 0, so the code adds logs instead. To
turn the logs back into probabilities, it subtracts the largest log score before
calling exp(). The highest-scoring class then becomes exp(0) = 1, so nothing
overflows or underflows. Dividing by the total makes the posteriors sum to 1.

**Why the variance floor and Laplace smoothing?**
Both prevent a zero from vetoing the whole product. Without the floor, a variance
of 0 causes a divide-by-zero. Without smoothing, a bin the model never saw for a
class has probability 0, which zeroes out that class entirely.

**What do the priors do?**
They shift the answer toward common classes. Cars are 61% of the crops. There's a
test that proves the priors are multiplied in: when the likelihoods tie, the ratio
of the posteriors equals the ratio of the priors exactly.

## The evaluation
**Why split by image?**
Crops from the same photo share lighting, camera height and even the same parked
cars. If one photo had crops in both train and test, the test score would be
inflated. A unit test checks that no image appears on both sides.

**How does "unable to identify" affect accuracy?** (This was the instructor's feedback.)
I report four numbers:
- **Coverage:** the share it answers (54.5%).
- **Accuracy when answered:** 76.5%.
- **Overall accuracy, counting "unable" as wrong:** 41.7%.
- **Forced accuracy, never refusing:** 66.5%.

I use forced accuracy to compare against the baselines, because the baselines never
refuse.

**Why a balanced mix too?**
With 61% cars, always guessing "car" already scores 61%. Balancing the classes
removes that advantage, and that's where Naive Bayes beats the rule: 61.0% vs 56.0%.

**What is McNemar's test?**
It compares two classifiers on the same crops using only the crops where they
disagree:
- b = crops A gets right and B gets wrong;
- c = crops B gets right and A gets wrong.

χ² = (|b − c| − 1)² / (b + c). A small p means the difference is unlikely to be
luck.

**What is ECE?**
Group the crops by stated confidence, then take a weighted average of
|accuracy − confidence| across the groups. 0 means its confidence is honest.

**How was the threshold chosen without cheating?**
With nested cross-validation:
1. Inside each training set, an inner 4-fold cross-validation picks the smallest
   threshold that reaches the target accuracy.
2. The held-out fold is used only once, to check the result.

For an 80% target, held-out accuracy came out at 80.2% (Gaussian) and 79.8%
(discretized). Only the discretized model can reach 90%: it hits 90.0% on held-out
images while answering 24% of boxes.

## The results and the "so what"
**Did Naive Bayes beat the rule?**
- The Gaussian model **tied** the rule in the natural mix (p = 0.46).
- It **won** in the balanced mix, on macro-F1 (the rule never says "other"), and
  when allowed to refuse.
- The discretized model beat every baseline on every metric.

**Why didn't more data help much?**
With only 39 parameters, the estimates settle after about 1,400 crops. The
remaining error is **bias** (wrong assumptions), not **variance** (too little
data). Changing the model gained more than adding 20× more data did.

**Biggest failure?**
The "other" class, at 13.8% recall. It mixes trucks, buses, motorbikes and
bicycles, which look like cars or people from above. One bell curve can't model
that mix.

Also, red cars seen lengthwise are called "person" with P = 1.000: a narrow box and
a reddish color are both counted as independent evidence for "person".

**Tactical bottom line?**
Use it as triage for an operator, not for autonomous targeting. A commander can
choose an accuracy target, such as 80%, and the threshold holds on new images. The
cost is coverage: with the discretized model, an 80% target answers 66% of the
boxes and sends the other 34% to a human. It classifies about 40,000 boxes
per second, so speed isn't a concern.

**What would you do next?**
- Make box sizes independent of altitude.
- Split "other" into sub-classes.
- Use Gaussian mixtures.
- Add the live detector's confidence score.
- Retrain on the drone's own camera.
