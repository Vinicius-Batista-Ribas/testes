from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
import pandas as pd

# Carregar os datasets de fake e true news
df = pd.read_csv('./archive/dataset.csv')

# Pre-processamento
# Para simplificar, usamos apenas a coluna 'text' para análise de conteúdo
texts = df['preprocessed_news'].astype(str).values  # Converter o conteúdo de texto em strings
labels = df['label'].values  # Usar a coluna de rótulo


# Exemplo de vetorizar os dados com TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(texts)  # text_data é a sua lista de textos

# Dividir os dados em treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=62)

# Treinar e avaliar o SVM
svm_model = SVC()
svm_model.fit(X_train, y_train)
y_pred_svm = svm_model.predict(X_test)
print("SVM Accuracy:", accuracy_score(y_test, y_pred_svm))
print(classification_report(y_test, y_pred_svm))
