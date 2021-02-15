```python
from sklearn.manifold import TSNE
%matplotlib inline
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
import plotly.express as px
```

**if data is numerical, use Euclidean distance in the code below**
```python
# visualize a dataset X, colored by y, in dimension (2, 3).
# right now TSNE works with categorical data with hamming distance.
def TSNE_graph(X, y, dimension, perplexity, num_iter):
  if dimension == 2:
    model = TSNE(n_components = dimension, perplexity= perplexity, random_state=0, metric = 'hamming', n_iter=num_iter)
    tsne_data = model.fit_transform(X)
    tsne_data = np.vstack((tsne_data.T, y)).T
    tsne_df = pd.DataFrame(data=tsne_data, columns=("Dim_1", "Dim_2", "label"))
    sns.FacetGrid(tsne_df, hue="label", height = 6).map(plt.scatter, "Dim_1", "Dim_2").add_legend()
    plt.show()
  elif dimension == 3:
    model = TSNE(n_components=3, random_state=0, perplexity=perplexity,metric = 'hamming', n_iter=num_iter)
    tsne_data = model.fit_transform(X)
    tsne_data = np.vstack((tsne_data.T, y)).T
    tsne_df = pd.DataFrame(data=tsne_data, columns=("Dim_1", "Dim_2", 'Dim_3', "label"))
    fig = px.scatter_3d(tsne_df, x='Dim_1', y='Dim_2', z='Dim_3',
              color='label')
    fig.show()
  else:
    print('don\'t support dimension other than 2, 3')
    return
```