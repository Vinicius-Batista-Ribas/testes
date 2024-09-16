import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Carregar os dados
data_false = pd.read_csv('archive/BuzzFeed_fake_news_content.csv')
data_true = pd.read_csv('archive/BuzzFeed_real_news_content.csv')

# Adicionar rótulos
data_true['label'] = 1
data_false['label'] = 0

# Combinar os dados
data_complete = pd.concat([data_false, data_true], ignore_index=True)

# Preparar os dados
text_data = data_complete['text']
y = data_complete['label']

# Vetorizar os dados com TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(text_data)

# Dividir os dados em treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=62)

# Definir o classificador base
base_classifier = DecisionTreeClassifier(max_depth=1)

# Definir o modelo AdaBoost
ada_model = AdaBoostClassifier(base_classifier, random_state=62)

# Definir a grid de parâmetros para o GridSearchCV
param_grid = {
    'n_estimators': [50, 100, 200],
    'algorithm': ['SAMME', 'SAMME.R']
}

# Configurar o GridSearchCV
grid_search = GridSearchCV(estimator=ada_model, param_grid=param_grid, scoring='accuracy', cv=5, verbose=2, n_jobs=-1)

# Treinar o modelo com GridSearchCV
grid_search.fit(X_train, y_train)

# Melhor combinação de hiperparâmetros
print("Melhores parâmetros encontrados:", grid_search.best_params_)

# Prever com o melhor modelo
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

# Avaliar o modelo
print("AdaBoost Accuracy:", accuracy_score(y_test, y_pred))
print("AdaBoost Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
