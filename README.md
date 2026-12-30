Article Clustering and Dimensionality Reduction
Overview

A machine learning pipeline that performs article clustering using K-Means and Principal Component Analysis (PCA).

The project compares clustering performance on original 100-dimensional article embeddings and reduced 10-dimensional representations to evaluate the impact of dimensionality reduction on clustering quality.

Key Features
Article embedding processing
K-Means clustering
Principal Component Analysis (PCA)
Dimensionality reduction (100D to 10D)
Cluster distribution analysis
Clustering performance evaluation
Completeness score
V-measure score
Machine Learning Workflow
Load article embeddings and group labels.
Convert input vectors into NumPy arrays.
Apply K-Means clustering to original 100-dimensional embeddings.
Reduce dimensionality from 100D to 10D using PCA.
Apply K-Means clustering to reduced embeddings.
Compare cluster distributions.
Evaluate clustering quality using Completeness and V-measure.
Calculate the explained variance ratio of PCA.
Algorithms Used
K-Means Clustering

Groups similar article embeddings into 10 clusters based on feature similarity.

Principal Component Analysis (PCA)

Reduces the embedding dimensions from 100 to 10 while retaining as much variance as possible.

Evaluation Metrics
Metric	Purpose
Completeness Score	Measures whether members of the same actual group are assigned to the same cluster.
V-Measure Score	Evaluates clustering using homogeneity and completeness.
Explained Variance	Measures information retained after PCA.
Technologies Used
Python 3
NumPy
Scikit-learn
K-Means
PCA
Unsupervised Machine Learning
Project Objective

To investigate how dimensionality reduction affects clustering performance, computational efficiency, and information retention when working with high-dimensional article embeddings.
