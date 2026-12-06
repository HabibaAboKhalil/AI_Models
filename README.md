# AI & Machine Learning Models

A set of machine-learning notebooks I wrote and use in my teaching, covering the core model families from regression to deep learning. Every notebook is self-contained and written in Python with scikit-learn, Keras/TensorFlow and matplotlib.

| Notebook | Task | Dataset | Libraries |
|---|---|---|---|
| [`linear_regression.ipynb`](linear_regression.ipynb) | Predict an employee's salary from years of experience | Salary_Data.csv | scikit-learn, pandas, matplotlib |
| [`Logistic_Regression.ipynb`](Logistic_Regression.ipynb) | Predict whether a user purchased a product | Social_Network_Ads.csv | scikit-learn |
| [`Dessision_tree_SVM.ipynb`](Dessision_tree_SVM.ipynb) | Same purchase prediction, with a decision tree and an SVM | Social_Network_Ads.csv | scikit-learn |
| [`clustering_KMeans.ipynb`](clustering_KMeans.ipynb) | Segment mall customers into groups | Mall_Customers.csv | scikit-learn, matplotlib |
| [`ANN.ipynb`](ANN.ipynb) | Predict diabetes with a multilayer perceptron | diabetes3.csv | Keras |
| [`CNN_Mnist.ipynb`](CNN_Mnist.ipynb) | Handwritten digit classification | MNIST (loaded through Keras) | TensorFlow / Keras |

## What each notebook covers

- **Regression** — train/test split, fitting the model, predicting, evaluating with mean absolute error, and plotting the regression line against the data.
- **Classification** — feature scaling, training logistic regression, a decision tree and an SVM, then comparing their predictions on the same data.
- **Clustering** — the elbow method to choose the number of clusters, then K-Means and a visualisation of the resulting segments.
- **Neural networks** — building a sequential Keras model layer by layer, compiling, training over epochs, and reading the loss and accuracy curves.
- **Convolutional networks** — reshaping MNIST into image tensors, building convolution and pooling layers, training, and evaluating on the test set.

## Running a notebook

Open any notebook in Jupyter or Google Colab and run the cells in order.

The notebooks were written in Google Colab and read their CSVs from `/content/`, so the data files are not stored in this repository. To run one locally, download the dataset and point the `read_csv` line at your own path — for example:

```python
dataset = pd.read_csv("Salary_Data.csv")
```

All the datasets above are small public ones (Salary_Data, Social_Network_Ads, Mall_Customers, the Pima-style diabetes set); MNIST downloads itself through `keras.datasets`.
