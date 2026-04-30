# Model Explanations — MediFlow Personal Reference

A plain-language breakdown of each model used, how it works, and why it likely performed the way it did on the severe PPH dataset.

---

## The Dataset Context (Keep in Mind)

- 223 patients, 6 features
- 29.1% positive class (severe PPH) — moderately imbalanced
- Two dominant predictors: LSCS delivery and unbooked status
- Small dataset — models that are too complex will overfit

---

## 1. Logistic Regression
**Results: Accuracy 0.7612 | ROC AUC 0.7420 | Recall 0.65 | F1 0.6190**

### How it works
Logistic regression fits a straight line (in log-odds space) through your data. For each patient it calculates a weighted sum of their feature values, passes it through a sigmoid function, and outputs a probability between 0 and 1. If the probability exceeds 0.5, it predicts severe PPH.

It's called a "linear" model because the decision boundary it draws between the two classes is always a straight line (or flat plane in multiple dimensions).

### Why it performed this way
- It's a solid baseline. The two strongest predictors (LSCS, booking status) have a clear, roughly linear relationship with the outcome, which plays to logistic regression's strengths.
- The F1 and Recall are moderate because the model is constrained — it can't capture non-linear interactions (e.g., "unbooked AND high parity AND long labour = much higher risk").
- With only 223 samples, the simplicity of logistic regression is actually an advantage — it doesn't overfit.

---

## 2. Decision Tree
**Results: Accuracy 0.6716 | ROC AUC 0.6734 | Recall 0.65 | F1 0.5417**

### How it works
A decision tree asks a series of yes/no questions about the patient's features (e.g., "Is delivery method LSCS? → Yes → Is patient unbooked? → ...") and follows a branching path until it reaches a leaf node that says "severe PPH" or "not." It learns which questions to ask and in what order from the training data.

### Why it performed this way
- **Worst overall performer.** Decision trees are notorious for overfitting on small datasets — they memorize the training data rather than learning generalizable patterns.
- The low ROC AUC (0.6734) means its probability estimates are unreliable — it's not very confident at the right times.
- Its Recall matched logistic regression (0.65), but the lower precision dragged down the F1.
- Without pruning or a depth limit (none was set), the tree likely grew too deep and learned noise in the training data.

---

## 3. Random Forest
**Results: Accuracy 0.7463 | ROC AUC 0.7670 | Recall 0.70 | F1 0.6222**

### How it works
A random forest builds hundreds of decision trees, each trained on a random subset of the data and a random subset of the features. When predicting, every tree votes, and the majority vote (or averaged probability) wins. This "ensemble" approach corrects for the individual tree's tendency to overfit.

### Why it performed this way
- Better than the single decision tree in every metric — this is expected. Averaging many imperfect trees washes out the noise.
- **Highest recall among the baseline models (0.70)** — it correctly identified 70% of severe PPH cases, which is clinically valuable.
- The ROC AUC of 0.7670 is also the best of the baseline three, meaning its probability scores are well-calibrated.
- Still limited by the small dataset — not enough samples to fully exploit the power of 100+ trees.

---

## 4. SVM (Support Vector Machine)
**Results: Accuracy 0.8060 | ROC AUC 0.7973 | Recall 0.75 | F1 0.6977**
**🏆 Best overall model**

### How it works
SVM finds the "widest possible street" (called the maximum-margin hyperplane) between the two classes. Points near the boundary (the "support vectors") determine where the street goes. It uses a mathematical trick called the **kernel trick** (RBF kernel by default) to handle cases where the classes aren't linearly separable — it maps the data into a higher-dimensional space where a flat boundary can separate them.

It requires standardized (scaled) features because it measures distances between data points — if one feature has values in the thousands and another in the single digits, the large-valued feature will dominate.

### Why it performed this way
- **Best on 4 of 5 metrics.** The RBF kernel allowed SVM to capture non-linear relationships between features (e.g., the combined effect of LSCS + unbooked status) that logistic regression couldn't.
- With only 6 features and 223 samples, SVM's high-dimensional mapping via the kernel trick adds useful complexity without the overfitting risk that tree-based models face.
- Feature scaling (StandardScaler) was applied, which is essential for SVM — this likely contributed significantly to its strong performance.
- Small datasets tend to suit SVM well: it focuses on the boundary cases (support vectors) rather than trying to model every data point.

---

## 5. Gradient Boosting
**Results: Accuracy 0.7015 | ROC AUC 0.7202 | Recall 0.70 | F1 0.5833**

### How it works
Gradient boosting builds decision trees **sequentially** rather than in parallel like Random Forest. Each new tree is trained to correct the errors of the previous one — it "boosts" weak learners by focusing on the cases the current model gets wrong. The final prediction is the sum of all the trees' contributions.

### Why it performed this way
- **Underperformed expectations.** Gradient Boosting is powerful but particularly prone to overfitting on small datasets — it kept doubling down on fixing training errors until it started memorizing them.
- The low accuracy (0.7015) and F1 (0.5833) suggest it overfit more than Random Forest despite similar underlying tree logic.
- With default hyperparameters and no regularization tuning (e.g., `max_depth`, `learning_rate`, `n_estimators`), it likely grew too aggressively.
- If the dataset were larger or hyperparameters were tuned with cross-validation, Gradient Boosting would likely perform much better.

---

## 6. Neural Network (MLP — Multi-Layer Perceptron)
**Results: Accuracy 0.7761 | ROC AUC 0.8527 | Recall 0.65 | F1 0.6341**
**🏅 Best ROC AUC**

### How it works
A neural network is a chain of mathematical layers. The input (patient features) passes through hidden layers of "neurons" — each neuron computes a weighted sum of its inputs, applies a non-linear function (ReLU here), and passes the result forward. The final layer outputs a probability. During training, the network adjusts all the weights using **backpropagation** — repeatedly tweaking them to minimize prediction errors.

The architecture used was:
```
6 input features → [64 neurons] → [32 neurons] → 1 output (probability)
```

### Why it performed this way
- **Highest ROC AUC (0.8527)** — the MLP produces the best-calibrated probability estimates. It's best at saying "this patient has a 78% chance of severe PPH" rather than just "yes/no."
- However, Recall dropped to 0.65 (same as logistic regression) — it struggles to catch all severe PPH cases at the default 0.5 threshold. This could be improved by lowering the classification threshold (e.g., predict "severe" if probability > 0.35).
- Neural networks need a lot of data to shine — 223 samples is very small for a network with 64×32 = 2,048+ parameters. It likely learned good general patterns but was constrained by the data volume.
- Feature scaling was applied (required for gradient-based learning) — without this, it would have performed much worse.

---

## 7. XGBoost
**Results: Accuracy 0.7612 | ROC AUC 0.7601 | Recall 0.65 | F1 0.6190**

### How it works
XGBoost is an optimized, faster implementation of Gradient Boosting with built-in regularization (L1 and L2 penalties on tree weights). It's widely used in tabular data competitions because of its speed and robustness. Like Gradient Boosting, it builds trees sequentially, but it handles missing values natively and uses second-order gradient information for faster convergence.

### Why it performed this way
- **Identical to Logistic Regression** on Accuracy, Recall, and F1 — which is surprising but explainable.
- The dataset is very small (223 rows) and has only 6 features. XGBoost's strength is on wide, complex tabular datasets — there simply isn't enough data here to exploit its sequential boosting advantage.
- With default hyperparameters and no tuning, it converged to a solution similar to logistic regression, suggesting the underlying signal in the data is linear enough that the boosting didn't add much.
- Its ROC AUC (0.7601) is decent and would likely improve significantly with hyperparameter tuning or a larger dataset.

---

## Summary Table

| Model | Strength | Weakness | Best Suited For |
|-------|----------|----------|-----------------|
| Logistic Regression | Simple, interpretable, stable | Can't capture non-linear patterns | Small datasets with linear relationships |
| Decision Tree | Interpretable, fast | Overfits badly on small data | Large datasets with complex rules |
| Random Forest | Robust, reduces overfitting | Black box, slow on large data | Medium-to-large tabular datasets |
| **SVM** | **Excellent on small datasets, handles non-linearity via kernel** | Slow on large data, needs scaling | **Small datasets — ideal here** |
| Gradient Boosting | Powerful when tuned | Overfits without tuning on small data | Large datasets with careful tuning |
| **Neural Network (MLP)** | **Best probability calibration** | Needs large data, computationally heavier | Large datasets, image/text/complex patterns |
| XGBoost | Fast, built-in regularization | Needs tuning to outperform simpler models | Medium-to-large tabular datasets |

---

## Evaluation Metrics — How They Work & Which Matter Most For PPH

All metrics are derived from a **confusion matrix** — a 2×2 table that compares what the model predicted vs. what actually happened.

```
                    Predicted: No PPH    Predicted: Severe PPH
Actual: No PPH       True Negative (TN)    False Positive (FP)
Actual: Severe PPH   False Negative (FN)   True Positive (TP)
```

The two most consequential cells for a clinical system are:
- **FN (False Negative):** Model said "no severe PPH" — but the patient had it. ← Most dangerous outcome.
- **FP (False Positive):** Model raised an alarm — but the patient was fine. ← Costly but survivable.

---

### Accuracy
$$\text{Accuracy} = \frac{TP + TN}{\text{Total}}$$

Fraction of all predictions that were correct. **Least useful metric here** — because the dataset is imbalanced (70.9% No PPH), a model that always says "no PPH" would score 70.9% accuracy without learning anything. Never use accuracy alone for medical classification.

---

### Recall (Sensitivity / True Positive Rate)
$$\text{Recall} = \frac{TP}{TP + FN}$$

Of all patients who actually had severe PPH, how many did the model catch? Every missed case (FN) is a patient who didn't receive timely intervention. **This is the most clinically important metric for PPH prediction.**

> SVM got Recall = 0.75, meaning it caught 75% of actual severe PPH cases. The other 25% were missed — a key limitation to address with more data or threshold tuning.

---

### Precision
$$\text{Precision} = \frac{TP}{TP + FP}$$

Of all patients the model flagged as severe PPH, how many actually were? Low precision means many false alarms — unnecessary interventions, wasted resources. Important, but in a life-or-death context, a false alarm is less harmful than a missed case. There is always a tradeoff: **increasing recall typically decreases precision and vice versa.**

---

### F1 Score
$$\text{F1} = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

The harmonic mean of precision and recall — punishes extreme imbalances between the two. If a model has perfect recall but terrible precision (flags everyone as "severe"), F1 will still be low. **A good single-number summary for imbalanced datasets, more meaningful than accuracy here.**

> SVM's F1 of 0.6977 is the highest of all models, confirming it best balances catching true cases without too many false alarms.

---

### ROC AUC (Area Under the ROC Curve)
The ROC curve plots **True Positive Rate (Recall) vs. False Positive Rate** at every possible classification threshold (not just 0.5). AUC measures the area under this curve:

- **AUC = 1.0:** Perfect model — ranks all severe PPH cases above all non-cases
- **AUC = 0.5:** Random guessing — no better than a coin flip
- **AUC = 0.85:** On average, a randomly chosen severe PPH patient scores higher than a randomly chosen non-PPH patient 85% of the time

This is **threshold-independent** — it measures the quality of the model's probability ranking rather than its binary yes/no decision. Critical for risk stratification ("this patient is high risk vs. low risk") rather than just binary classification.

> MLP had the best ROC AUC (0.8527) — its probability estimates are the most reliable for expressing risk as a percentage. SVM was close at 0.7973.

---

### Which Metrics Are Favorites For Our Case?

| Priority | Metric | Why |
|----------|--------|-----|
| **1st** | **Recall** | Missing a severe PPH case (FN) is clinically dangerous — a woman could haemorrhage and die undetected. Maximize this first. |
| **2nd** | **ROC AUC** | Needed if the prototype outputs a risk score (e.g., "78% risk"). AUC tells you how meaningful that ranking is for triaging patients. |
| **3rd** | **F1 Score** | Captures the recall/precision balance in one number. Better for comparing models on an imbalanced dataset than accuracy. |
| **4th** | **Accuracy** | Misleading here. With 70.9% majority class, it inflates without reflecting real clinical value. Report it, but don't select models based on it alone. |

#### Practical Implication for MediFlow

The default classification threshold is 0.5 — the model predicts "severe PPH" only if its probability output is > 50%. Because **missing a case matters more than a false alarm**, the threshold could be lowered (e.g., to 0.35) to increase recall at the cost of some precision. This is a deliberate clinical design decision, not a model failure.

---

## Key Takeaway

The dataset is small and the two dominant signals (LSCS, booking status) are strong and relatively linear. This favours simpler, well-regularized models. **SVM wins here** because its kernel method adds just enough non-linear flexibility without overfitting. **The MLP's superior ROC AUC** suggests that with more data, a neural network would likely dominate — the probability scores it produces are the best-calibrated of all models.

For the MediFlow prototype: **use SVM** for the binary prediction, but consider **outputting the MLP's probability score** if you want the most reliable risk percentage for the clinician.

---

*Personal reference — MediFlow Mini Project, March 2026.*
