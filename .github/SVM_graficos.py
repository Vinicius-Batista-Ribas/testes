import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Carregar os datasets de fake e true news
df = pd.read_csv('./archive/dataset.csv')

# Pré-processamento (garante que o modelo receba dados limpos)
texts = df['preprocessed_news'].astype(str).values  # Converter o conteúdo de texto em strings
labels = df['label'].values  # Usar a coluna de rótulo

# Vetorizar/Tokenizar os dados com TF-IDF
vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(texts)

# Divisão dos dados em treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)

# Definir o modelo SVM
svm_model = SVC(random_state=62)

# Definir a grid de parâmetros para o RandomizedSearchCV
param_dist = {
    'C': [0.1, 1, 10, 100],                # Parâmetro de regularização
    'kernel': ['linear', 'rbf', 'poly'],   # Tipos de kernel
    'gamma': ['scale', 'auto'],            # Coeficiente do kernel para 'rbf' e 'poly'
    'degree': [2, 3, 4]                    # Grau para o kernel polinomial
}

# Configurar o RandomizedSearchCV
random_search = RandomizedSearchCV(estimator=svm_model, param_distributions=param_dist, scoring='accuracy', cv=3, verbose=2, n_jobs=-1, n_iter=10)

# Treinar o modelo com RandomizedSearchCV
random_search.fit(X_train, y_train)

# Melhor combinação de hiperparâmetros
print("Melhores parâmetros encontrados:", random_search.best_params_)

# Prever com o melhor modelo
best_model = random_search.best_estimator_
y_pred = best_model.predict(X_test)

# Avaliar o modelo
conf_matrix = confusion_matrix(y_test, y_pred)
TN, FP, FN, TP = conf_matrix.ravel()
print("Acurácia:", accuracy_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("Precisão:", precision_score(y_test, y_pred))
print("Matriz de Confusão:")
print(conf_matrix)
print("Verdadeiros Positivos (TP):", TP)
print("Falsos Negativos (FN):", FN)
print("Falsos Positivos (FP):", FP)
print("Verdadeiros Negativos (TN):", TN)

# Armazenar as métricas
C_list = random_search.cv_results_['param_C'].data
accuracy_list = random_search.cv_results_['mean_test_score']
recall_list = []
precision_list = []

# Calcular recall e precisão para cada valor de 'C'
for C in C_list:
    model = SVC(C=C, random_state=62, gamma=random_search.best_params_['gamma'], kernel=random_search.best_params_['kernel'], degree=random_search.best_params_['degree'])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    recall_list.append(recall_score(y_test, y_pred))
    precision_list.append(precision_score(y_test, y_pred))

# Criar um DataFrame com as métricas
metrics_df = pd.DataFrame({
    'C': C_list,
    'accuracy': accuracy_list,
    'recall': recall_list,
    'precision': precision_list
})

# Gráfico de Acurácia
plt.figure(figsize=(8, 6))
sns.lineplot(data=metrics_df, x='C', y='accuracy', marker='o', color='blue')
plt.title('Acurácia vs. C (Parâmetro de Regularização)')
plt.xlabel('C')
plt.ylabel('Acurácia')
plt.grid(True)
plt.show()

# Gráfico de Recall
plt.figure(figsize=(8, 6))
sns.lineplot(data=metrics_df, x='C', y='recall', marker='o', color='orange')
plt.title('Recall vs. C (Parâmetro de Regularização)')
plt.xlabel('C')
plt.ylabel('Recall')
plt.grid(True)
plt.show()

# Gráfico de Precisão
plt.figure(figsize=(8, 6))
sns.lineplot(data=metrics_df, x='C', y='precision', marker='o', color='green')
plt.title('Precisão vs. C (Parâmetro de Regularização)')
plt.xlabel('C')
plt.ylabel('Precisão')
plt.grid(True)
plt.show()
