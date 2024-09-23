import pandas as pd
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Carregar os datasets de fake e true news
df = pd.read_csv('./archive/dataset.csv')

# Pré-processamento
texts = df['preprocessed_news'].astype(str).values  # Converter o conteúdo de texto em strings
labels = df['label'].values  # Usar a coluna de rótulo

# Vetorizar os dados com TF-IDF
vectorizer = TfidfVectorizer(max_features=3000)  # Reduzido de 5000 para 3000
X = vectorizer.fit_transform(texts)

# Divisão dos dados em treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)

# Definir o modelo XGBoost
xgb_model = xgb.XGBClassifier(eval_metric='logloss', random_state=62, tree_method='hist')  # Usando tree_method='hist'

# Definir a grid de parâmetros para o RandomizedSearchCV
param_dist = {
    'n_estimators': [50, 100],  # Reduzido para 50 e 100
    'learning_rate': [0.01, 0.1],
    'max_depth': [3, 4],  # Reduzido
    'subsample': [0.8, 0.9],
    'colsample_bytree': [0.8, 0.9]
}

# Configurar o RandomizedSearchCV
random_search = RandomizedSearchCV(estimator=xgb_model, param_distributions=param_dist, scoring='accuracy', cv=3, verbose=2, n_jobs=-1, n_iter=10)  # n_iter=10 para amostrar 10 combinações

# Treinar o modelo com RandomizedSearchCV
random_search.fit(X_train, y_train)

# Melhor combinação de hiperparâmetros
print("Melhores parâmetros encontrados:", random_search.best_params_)

# Prever com o melhor modelo
best_model = random_search.best_estimator_
y_pred = best_model.predict(X_test)

# Avaliar o modelo
print("Acurácia do XGBoost:", accuracy_score(y_test, y_pred))
print("Relatório de Classificação do XGBoost:")
print(classification_report(y_test, y_pred))
print("Matriz de Confusão:")
print(confusion_matrix(y_test, y_pred))
