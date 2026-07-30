# AI-ML Assignment 8 — Handwritten Digit Recognition using ANN

## Name: Aarya Shirsath
## Registration no. 23BCE10884

## Objective
Build an Artificial Neural Network (ANN) to classify handwritten digits (0–9) from the MNIST
dataset, simulating an automated postal-code digit recognition system for a postal service
organization.

## Dataset Link
MNIST Handwritten Digits Dataset (CSV format) — Kaggle:
https://www.kaggle.com/datasets/oddrationale/mnist-in-csv

> The dataset is **not** included in this repository. Download `mnist_train.csv` and
> `mnist_test.csv` from the Kaggle link above and place them in the repository root before
> running the notebook.

## Libraries Used
- `pandas` — data loading and exploration
- `numpy` — array operations
- `matplotlib`, `seaborn` — visualization (sample digits, confusion matrix, accuracy/loss curves)
- `scikit-learn` — train/test split, confusion matrix, classification report
- `tensorflow` / `keras` — building, compiling, and training the ANN

## Methodology
1. **Data Understanding** — Loaded the MNIST CSV dataset with Pandas, inspected the first five
   records, identified the 784 pixel columns as input features and the `label` column as the
   target, checked dataset dimensions/summary info, and visualized one sample digit.
2. **Data Preprocessing** — Checked for missing values, separated features/target, normalized
   pixel values to the 0–1 range, split data into 80% training / 20% testing, and one-hot encoded
   the labels using `to_categorical`.
3. **Model Development** — Built a fully-connected ANN using TensorFlow/Keras and trained it for
   10 epochs with the Adam optimizer and categorical crossentropy loss.
4. **Model Evaluation** — Evaluated the trained model using test accuracy, a confusion matrix,
   and a classification report, and plotted accuracy/loss curves across epochs.
5. **Conclusion** — Summarized key findings, the role of hidden layers, an advantage of Deep
   Learning over traditional ML, and a limitation of the ANN approach.

## Model Architecture
| Layer            | Units | Activation |
|-------------------|-------|------------|
| Input             | 784   | —          |
| Hidden Layer 1    | 128   | ReLU       |
| Hidden Layer 2    | 64    | ReLU       |
| Output Layer      | 10    | Softmax    |

- **Optimizer:** Adam
- **Loss Function:** Categorical Crossentropy
- **Metric:** Accuracy
- **Epochs:** 10

## Results
- **Test Accuracy: ~97.3%** (11,677 / 12,000 correct on the held-out test set) after 10 training
  epochs.
- **Test Loss: 0.1090**
- The confusion matrix shows most misclassifications occur between visually similar digit pairs —
  notably 32 nines misclassified as 4s, 22 fives misclassified as 3s, and smaller amounts of
  confusion between 7s and 1s/8s.
- Training accuracy climbed to ~99.3% while validation accuracy stabilized around 97–97.5%,
  showing good generalization with only a small, expected train/validation gap.
- Both training and validation loss decreased steadily and smoothly across all 10 epochs, with no
  signs of instability or divergence, confirming the Adam optimizer converged well.

## Conclusion
This project successfully built and trained an Artificial Neural Network to classify handwritten
digits from the MNIST dataset, achieving strong test accuracy using a simple three-layer
architecture (128 → 64 → 10 neurons). Hidden layers are essential because they allow the network
to learn increasingly abstract, non-linear combinations of pixel intensities — earlier layers
capture local stroke patterns, and later layers combine these into higher-level digit shapes.
Compared to traditional Machine Learning approaches, Deep Learning's main advantage is automatic
feature learning instead of hand-engineered features. A key limitation of this ANN is that it
flattens the image into a vector and ignores spatial pixel relationships, making it less efficient
than a Convolutional Neural Network (CNN) at exploiting local patterns or handling shifts and
distortions in handwriting.

## How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow
jupyter notebook Assignment-8.ipynb
```