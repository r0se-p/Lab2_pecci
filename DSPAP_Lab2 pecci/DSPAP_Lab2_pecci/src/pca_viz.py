
from typing import List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np



def plot_correlation_circle(pca, features, pc_x=1, pc_y=2):
    """
    Plot a PCA correlation circle for two selected principal components.

    Parameters
    ----------
    pca : sklearn.decomposition.PCA
        Fitted PCA object (after StandardScaler + PCA).
    features : list of str
        Feature names used in PCA.
    pc_x : int, default=1
        Principal component index for the X-axis (1-based).
    pc_y : int, default=2
        Principal component index for the Y-axis (1-based).

    Returns
    -------
    None
        Displays a matplotlib figure with the correlation circle.
    """
    # Extract loadings for the selected principal components
    loadings = pca.components_.T
    pc1 = loadings[:, pc_x - 1]
    pc2 = loadings[:, pc_y - 1]

    # Draw the unit circle
    circle = plt.Circle((0,0), 1, color='gray', fill=False, linestyle='--')
    plt.gca().add_artist(circle)

    # Plot arrows and labels for each feature
    for i, feature in enumerate(features):
        plt.arrow(0, 0, pc1[i], pc2[i], head_width=0.05, head_length=0.05, fc='r', ec='r')
        plt.text(pc1[i]*1.1, pc2[i]*1.1, feature, fontsize=10)

    # Axis labels with explained variance
    explained_var = pca.explained_variance_ratio_
    plt.xlabel("PC{} ({}%)".format(pc_x, round(explained_var[pc_x - 1]*100, 1)))
    plt.ylabel("PC{} ({}%)".format(pc_y, round(explained_var[pc_y - 1]*100, 1)))
    
    # Add reference lines and formatting
    plt.axhline(0, color='gray', linewidth=0.5)
    plt.axvline(0, color='gray', linewidth=0.5)
    plt.title("Correlation Circle (PC{} vs PC{})".format(pc_x, pc_y))
    plt.axis("equal")
    plt.show()
