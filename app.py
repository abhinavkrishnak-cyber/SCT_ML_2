import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

st.title("Customer Segmentation using K-Means")

data = pd.read_csv("Mall_Customers.csv")

st.subheader("Dataset")
st.write(data.head())

X = data.iloc[:, [3, 4]].values

clusters = st.slider("Select Number of Clusters", 2, 10, 5)

kmeans = KMeans(n_clusters=clusters, random_state=42)
y_kmeans = kmeans.fit_predict(X)

fig, ax = plt.subplots()

for i in range(clusters):
    ax.scatter(
        X[y_kmeans == i, 0],
        X[y_kmeans == i, 1],
        label=f"Cluster {i+1}"
    )

ax.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=200,
    marker="X",
    label="Centroids"
)

ax.set_xlabel("Annual Income")
ax.set_ylabel("Spending Score")
ax.legend()

st.pyplot(fig)