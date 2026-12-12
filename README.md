# MNIST Digit Recognition with Logistic Regression (From Scratch)

Recognising handwritten digits (0-9) from the MNIST dataset using **pure machine learning**.
The model is **multiclass logistic regression written from scratch with NumPy**. It does not use neural networks, kernels or ready-made classifiers. TensorFlow is used only to download the MNIST images.

**Final result: 91.84 % accuracy on the 10,000 test images.**

---

## How the model works

1. **One-vs-rest:** one yes/no classifier is trained for each digit ("is it a 7 or not?"), so 10 classifiers in total.
2. **Score and probability:** each classifier computes `z = w·x + b`, then `sigmoid(z)` turns it into a probability between 0 and 1.
3. **Cost:** cross-entropy (log loss) measures how wrong the probabilities are.
4. **Gradient descent:** the weights `w` and bias `b` are updated step by step to reduce the cost.
5. **Prediction:** the digit whose classifier gives the highest probability is the answer.

All of this (sigmoid, cost, gradients, training loop, L2 term) is written by hand in the notebooks.

## Project structure

```
mnist-logistic-regression/
├── notebooks/
│   ├── 01_learning_rate.ipynb         build the model, tune learning rate and iterations
│   ├── 02_l2_regularization.ipynb     add L2 regularisation, tune lambda
│   ├── 03_feature_engineering.ipynb   replace pixels with block averages
│   └── 04_final_model.ipynb           combine the best settings, final comparison
├── requirements.txt
└── README.md
```

Run the notebooks in order. Each one repeats the basic setup, so any of them can also be read on its own.

## Experiments

| # | Experiment | Settings tried | Chosen using |
|---|---|---|---|
| 1 | Learning rate and iterations | lr 0.01 / 0.1 / 0.5, iterations 1000 / 2000 | validation split (20 % of training data) |
| 2 | L2 regularisation | lambda 0, 1, 10, 100, 1000, 10000 | validation split |
| 3 | Feature engineering | average pixels in 2x2, 4x4 and 14x14 grids of blocks (4, 16, 196 features) | validation split |
| 4 | Final model | best settings from 1-3, all 784 pixels vs 196 region features | test set, used once at the end |

The test set was never used to choose settings. It was used only for the final scores.

## Results (10,000 test images)

| Step | Test accuracy |
|---|---|
| Baseline (lr 0.1, 1000 iterations) | 90.14 % |
| Tuned learning rate (lr 0.5, 2000 iterations; trained on 80 % of the data) | 91.58 % |
| L2 regularisation (best lambda = 0) | 90.18 % |
| Feature engineering, 196 region features (lr 0.5, 2000 iterations) | 90.91 % |
| **Final model: all 784 pixels, lr 0.5, 2000 iterations** | **91.84 %** |

Validation accuracy for the learning-rate search:

| Learning rate | 1000 iterations | 2000 iterations |
|---|---|---|
| 0.01 | 84.48 % | 86.07 % |
| 0.1 | 88.60 % | 89.49 % |
| 0.5 | 90.29 % | **90.66 %** |

## What I found

- **Learning rate and iterations helped the most.** A larger learning rate with more iterations raised accuracy from 90.14 % to about 91.6 %.
- **L2 regularisation did not help.** Validation accuracy went down as lambda grew (88.60 % at lambda 0, 82.49 % at lambda 10000), so lambda = 0 was best. The model is not overfitting much, so it does not need regularisation.
- **Averaging pixels did not help.** The 196-feature model (90.91 %) scored lower than the full-pixel model (91.84 %). Averaging 2x2 blocks removes fine detail, and a linear model cannot recover it.
- **Hardest digits:** in the baseline model, digit 5 had the lowest recall (0.80) and digit 8 the lowest precision (0.83). The confusion matrices in the notebooks show which digits get mixed up.

## Limitations

- Logistic regression is a **linear** model, so it has a ceiling on MNIST, around 92 %.
- Notebook 3 compared grids 2, 4 and 14 at lr 0.1 and never tried all 784 pixels. The comparison of 196 region features against all 784 pixels is in notebook 4, using the final settings (lr 0.5, 2000 iterations).
- Notebook 3 was saved without the printed output of its last cell (the feature-grid comparison). Re-run it to see those numbers.
- Training is slow because it uses plain gradient descent on 60,000 images. A full run of one notebook takes several minutes.

## How to run

```bash
git clone https://github.com/<your-username>/mnist-logistic-regression.git
cd mnist-logistic-regression
pip install -r requirements.txt
jupyter notebook
```

Open the notebooks in the `notebooks/` folder and choose Kernel > Restart & Run All.
If TensorFlow is not installed, notebook 4 downloads MNIST through scikit-learn instead.

## Possible next steps

- Models that can learn non-linear boundaries (to go beyond 92 %).
- Mini-batch gradient descent to train faster.
- Data augmentation, for example small shifts of the digits.

## Tools

Python, NumPy, Matplotlib, scikit-learn (data splitting and metrics only), TensorFlow (dataset download only).
