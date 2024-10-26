import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.svm import SVC

# Carregar os datasets de fake e true news
df = pd.read_csv('./archive/dataset.csv')

# Pre-processamento
texts = df['preprocessed_news'].astype(str).values  # Converter o conteúdo de texto em strings
labels = df['label'].values  # Usar a coluna de rótulo

# Vetorizar os dados com TF-IDF
vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(texts)

# Dividir os dados em treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=62)

# Parâmetros para otimização do SVM
param_dist = {
    'C': [0.1, 1, 10, 100],
    'gamma': [1, 0.1, 0.01, 0.001],
    'kernel': ['linear', 'rbf', 'poly', 'sigmoid']
}

# Configurar o RandomizedSearchCV para o SVM
svm_model = SVC()
random_search = RandomizedSearchCV(estimator=svm_model, param_distributions=param_dist, scoring='accuracy', cv=3, verbose=2, n_jobs=-1, n_iter=10)
random_search.fit(X_train, y_train)

# Melhor modelo encontrado
best_svm = random_search.best_estimator_

# Fazer predições e avaliar o SVM otimizado
y_pred_svm = best_svm.predict(X_test)
accuracy = accuracy_score(y_test, y_pred_svm)
recall = recall_score(y_test, y_pred_svm)
precision = precision_score(y_test, y_pred_svm)
f1 = f1_score(y_test, y_pred_svm)

# Criar um DataFrame com as métricas
metrics_df = pd.DataFrame({
    'Metric': ['Accuracy', 'Recall', 'Precision', 'F1-Score'],
    'Value': [accuracy, recall, precision, f1]
})

# Plotar os gráficos de métricas
plt.figure(figsize=(8, 6))
sns.barplot(data=metrics_df, x='Metric', y='Value', palette='viridis')

# Adicionar os valores no topo das barras
for index, row in metrics_df.iterrows():
    plt.text(index, row['Value'] + 0.01, f"{row['Value']:.2f}", color='black', ha="center", fontsize=12)

# Personalizar o gráfico
plt.title('Desempenho do Modelo SVM')
plt.ylabel('Valor')
plt.grid(True, axis='y', linestyle='--', alpha=0.7)
plt.ylim(0, 1.05)
plt.show()
