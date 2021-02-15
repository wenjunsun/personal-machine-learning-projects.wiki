Making 3-D scatter plots in python seems like a challenge, there are multiple packages that claim to do this job well, but package `plotly` does this extremely well.
for example, the following code plots 3-D scatter plot using `x, y, z` columns from dataframe `df`, each point is colored by column `species`. Also what is cool is this code generate an interactive plot in Jupyter notebook and Colab so you can drag your mouse to see the 3-D plot from different perspectives. Super cool!!!
```python
import plotly.express as px
df = px.data.iris()
fig = px.scatter_3d(df, x='sepal_length', y='sepal_width', z='petal_width',
              color='species')
fig.show()
```
