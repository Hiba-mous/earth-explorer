# Earth Explorer

An interactive computer-vision project that explores visual clusters in the EuroSAT satellite image dataset.

## What it does

- Extracts HOG features and colour histograms from satellite images.
- Standardizes and reduces the feature space with PCA.
- Compares K-Means, Ward hierarchical clustering, and DBSCAN.
- Displays a two-dimensional UMAP map of the observations.
- Shows representative images and lets a user compare a new image with learned K-Means clusters.
- Reports internal clustering measures and, for post-hoc interpretation, ARI/NMI against the dataset labels.

UMAP is only used to display the groups. Clustering and internal separation scores use the PCA features. Category labels are not inputs to the clustering algorithms.

## Run locally

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Activate the environment for your operating system
python -m pip install -r requirements.txt
streamlit run app.py
```

The app can download EuroSAT on first use or accept a local dataset archive. The dataset is not included in this repository.

## Notes

Cluster IDs do not correspond to class names. ARI and NMI are post-hoc comparisons and should be read separately from the unsupervised clustering process.
