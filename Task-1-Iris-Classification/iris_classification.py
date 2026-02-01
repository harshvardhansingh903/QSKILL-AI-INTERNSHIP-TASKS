import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, confusion_matrix

data = load_iris()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

plt.figure(figsize=(8,6))
for i, target_name in enumerate(data.target_names):
    plt.scatter(df[df['target']==i]['sepal length (cm)'], df[df['target']==i]['sepal width (cm)'], label=target_name)
plt.xlabel('sepal length (cm)')
plt.ylabel('sepal width (cm)')
plt.legend()
plt.title('Iris Sepal Length vs Width')
plt.savefig('outputs/sepal_scatter.png')
plt.close()

df.hist(figsize=(10,8))
plt.tight_layout()
plt.savefig('outputs/histograms.png')
plt.close()

X = df.drop('target', axis=1)
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

clf = LogisticRegression(max_iter=200)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='macro')
cm = confusion_matrix(y_test, y_pred)

print('Accuracy:', acc)
print('Precision:', prec)
print('Confusion Matrix:')
print(cm)
