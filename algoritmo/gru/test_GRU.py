import unittest
import pandas as pd
import tensorflow as tf
from tensorflow.keras.layers import TextVectorization
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GRU, Dense
from sklearn.model_selection import train_test_split

class TestGRUModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Carregar o dataset
        dataset_path = './dataset/dataset.csv'
        df = pd.read_csv(dataset_path)

        # Pré-processamento
        texts = df['preprocessed_news'].astype(str).values
        labels = df['label'].values

        # Vetorizar os dados com TextVectorization
        vectorizer = TextVectorization(max_tokens=3000, output_sequence_length=100)
        vectorizer.adapt(texts)
        X = vectorizer(texts).numpy()

        # Divisão dos dados em treino e teste
        cls.X_train, cls.X_val, cls.y_train, cls.y_val = train_test_split(X, labels, test_size=0.2, random_state=42)

        # Parâmetros
        cls.vocab_size = 3000
        cls.embedding_dim = 16
        cls.max_length = 100

    def build_model(self):
        model = Sequential([
            Embedding(self.vocab_size, self.embedding_dim, input_length=self.max_length),
            GRU(16, return_sequences=True, reset_after=True, recurrent_activation='sigmoid'),
            GRU(16, reset_after=True, recurrent_activation='sigmoid'),
            Dense(12, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
        return model

    def test_accuracy_epoch_10(self):
        model = self.build_model()
        model.fit(self.X_train, self.y_train, epochs=10, batch_size=64, validation_data=(self.X_val, self.y_val))
        loss, accuracy = model.evaluate(self.X_val, self.y_val)
        print(f'Acurácia após 10 épocas: {accuracy * 100:.2f}%')
        self.assertGreater(accuracy, 0.7)  # Exemplo de verificação de acurácia mínima

    def test_accuracy_epoch_20(self):
        model = self.build_model()
        model.fit(self.X_train, self.y_train, epochs=20, batch_size=64, validation_data=(self.X_val, self.y_val))
        loss, accuracy = model.evaluate(self.X_val, self.y_val)
        print(f'Acurácia após 20 épocas: {accuracy * 100:.2f}%')
        self.assertGreater(accuracy, 0.75)  # Exemplo de verificação de acurácia mínima

    def test_accuracy_epoch_30(self):
        model = self.build_model()
        model.fit(self.X_train, self.y_train, epochs=30, batch_size=64, validation_data=(self.X_val, self.y_val))
        loss, accuracy = model.evaluate(self.X_val, self.y_val)
        print(f'Acurácia após 30 épocas: {accuracy * 100:.2f}%')
        self.assertGreater(accuracy, 0.8)  # Exemplo de verificação de acurácia mínima
# corrigir o código para passar o parametro de epocas e depois plotar o grafico
if __name__ == '__main__':
    unittest.main()