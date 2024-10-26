from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import confusion_matrix
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.metrics import ConfusionMatrixDisplay
import pandas as pd
import matplotlib.pyplot as plt

# Carregar os datasets de fake e true news
df = pd.read_csv('./archive/dataset.csv')

# Pre-processamento
# Para simplificar, usamos apenas a coluna 'text' para análise de conteúdo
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
print("Best SVM Accuracy:", accuracy_score(y_test, y_pred_svm))
print(classification_report(y_test, y_pred_svm))

# Melhor combinação de hiperparâmetros
print("Melhores parâmetros encontrados:", random_search.best_params_)

# Avaliar o modelo
print("Acurácia:", accuracy_score(y_test, y_pred_svm))
print("Recall:", recall_score(y_test, y_pred_svm))
print("Precisão:", precision_score(y_test, y_pred_svm))

# Matriz de Confusão
conf_matrix = confusion_matrix(y_test, y_pred_svm)
ConfusionMatrixDisplay.from_estimator(best_svm, X_test, y_test, cmap='Blues')
plt.title('Matriz de Confusão')
plt.show()

# Extraindo os valores da matriz de confusão
TN, FP, FN, TP = conf_matrix.ravel()
print("Matriz de Confusão:")
print(conf_matrix)
print("Verdadeiros Positivos (TP):", TP)
print("Falsos Negativos (FN):", FN)
print("Falsos Positivos (FP):", FP)
print("Verdadeiros Negativos (TN):", TN)