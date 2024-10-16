import os
import pandas as pd
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Criar pasta 'Resultados-XGBoost' se não existir
output_dir = 'Resultados-XGBoost'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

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

# Definir o modelo XGBoost
xgb_model = xgb.XGBClassifier(eval_metric='logloss', random_state=62, tree_method='hist')  

# Definir a grid de parâmetros para o RandomizedSearchCV
param_dist = {
    'n_estimators': [50, 100, 150, 200, 250, 300], 
    'learning_rate': [0.01, 0.1], 
    'max_depth': [3, 4],  
    'subsample': [0.8, 0.9],
    'colsample_bytree': [0.8, 0.9] 
}

# Configurar o RandomizedSearchCV
random_search = RandomizedSearchCV(estimator=xgb_model, param_distributions=param_dist, scoring='accuracy', cv=3, verbose=2, n_jobs=-1, n_iter=10)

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
print("F1-Score:", f1_score(y_test, y_pred))
print("Matriz de Confusão:")
print(conf_matrix)
print("Verdadeiros Positivos (TP):", TP)
print("Falsos Negativos (FN):", FN)
print("Falsos Positivos (FP):", FP)
print("Verdadeiros Negativos (TN):", TN)

# Armazenar as métricas
n_estimators_list = random_search.cv_results_['param_n_estimators'].data
accuracy_list = random_search.cv_results_['mean_test_score']
recall_list = []
precision_list = []
f1_list = []

# Calcular recall, precisão e F1-Score para cada valor de n_estimators
for n in n_estimators_list:
    model = xgb.XGBClassifier(n_estimators=n, eval_metric='logloss', random_state=62, tree_method='hist')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    recall_list.append(recall_score(y_test, y_pred))
    precision_list.append(precision_score(y_test, y_pred))
    f1_list.append(f1_score(y_test, y_pred))

# Criar um DataFrame com as métricas
metrics_df = pd.DataFrame({
    'n_estimators': n_estimators_list,
    'accuracy': accuracy_list,
    'recall': recall_list,
    'precision': precision_list,
    'f1_score': f1_list
})

# Gráfico de Acurácia
plt.figure(figsize=(8, 6))
sns.lineplot(data=metrics_df, x='n_estimators', y='accuracy', marker='o', color='blue')
plt.title('Acurácia vs. n_estimators')
plt.xlabel('n_estimators')
plt.ylabel('Acurácia')
plt.grid(True)
# Salvar o gráfico como imagem
plt.savefig(f'{output_dir}/grafico_acuracia.png')
plt.show()

# Gráfico de Recall
plt.figure(figsize=(8, 6))
sns.lineplot(data=metrics_df, x='n_estimators', y='recall', marker='o', color='orange')
plt.title('Recall vs. n_estimators')
plt.xlabel('n_estimators')
plt.ylabel('Recall')
plt.grid(True)
# Salvar o gráfico como imagem
plt.savefig(f'{output_dir}/grafico_recall.png')
plt.show()

# Gráfico de Precisão
plt.figure(figsize=(8, 6))
sns.lineplot(data=metrics_df, x='n_estimators', y='precision', marker='o', color='green')
plt.title('Precisão vs. n_estimators')
plt.xlabel('n_estimators')
plt.ylabel('Precisão')
plt.grid(True)
# Salvar o gráfico como imagem
plt.savefig(f'{output_dir}/grafico_precisao.png')
plt.show()

# Gráfico de F1-Score
plt.figure(figsize=(8, 6))
sns.lineplot(data=metrics_df, x='n_estimators', y='f1_score', marker='o', color='red')
plt.title('F1-Score vs. n_estimators')
plt.xlabel('n_estimators')
plt.ylabel('F1-Score')
plt.grid(True)
# Salvar o gráfico como imagem
plt.savefig(f'{output_dir}/grafico_f1score.png')
plt.show()

# Salvar resultados e métricas em um arquivo de texto
with open(f'{output_dir}/resultados_XGBoost.txt', 'w') as file:
    # Salvar os melhores parâmetros encontrados
    file.write("Melhores parâmetros encontrados:\n")
    file.write(str(random_search.best_params_) + '\n\n')
    
    # Salvar as métricas de avaliação
    file.write(f"Acurácia: {accuracy_score(y_test, y_pred):.4f}\n")
    file.write(f"Recall: {recall_score(y_test, y_pred):.4f}\n")
    file.write(f"Precisão: {precision_score(y_test, y_pred):.4f}\n")
    file.write(f"F1-Score: {f1_score(y_test, y_pred):.4f}\n\n")
    
    # Salvar a matriz de confusão
    file.write("Matriz de Confusão:\n")
    file.write(str(conf_matrix) + '\n\n')
    
    file.write(f"Verdadeiros Positivos (TP): {TP}\n")
    file.write(f"Falsos Negativos (FN): {FN}\n")
    file.write(f"Falsos Positivos (FP): {FP}\n")
    file.write(f"Verdadeiros Negativos (TN): {TN}\n\n")

    # Salvar as métricas para cada valor de n_estimators
    file.write("Métricas para diferentes valores de n_estimators:\n")
    for i, n in enumerate(n_estimators_list):
        file.write(f"n_estimators: {n}\n")
        file.write(f"Acurácia: {accuracy_list[i]:.4f}\n")
        file.write(f"Recall: {recall_list[i]:.4f}\n")
        file.write(f"Precisão: {precision_list[i]:.4f}\n")
        file.write(f"F1-Score: {f1_list[i]:.4f}\n\n")
