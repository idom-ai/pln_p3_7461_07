"""
classifiers.py - EJERCICIOS 1 y 2: clasificadores de reviews con redes neuronales de PyTorch.

  - EmbeddingClassifier (ejercicio 1): MLP o RNN (ej1/arquitecturas/) con embeddings estáticos.
  - BertClassifier (ejercicio 2): ajuste fino (fine-tuning) de un BERT preentrenado pequeño.

Las dos redes se envuelven con skorch, que las convierte en clasificadores de scikit-learn
(fit / predict) y se encarga del bucle de entrenamiento.
"""
import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.class_weight import compute_class_weight
from skorch import NeuralNetClassifier
from skorch.callbacks import EarlyStopping
from skorch.dataset import Dataset
from skorch.helper import predefined_split
from transformers import BertForSequenceClassification, BertTokenizer

# GPU si la hay: CUDA (Windows con NVIDIA), MPS (Mac con Apple Silicon) o, si no, CPU
if torch.cuda.is_available():
    DISPOSITIVO = 'cuda'
elif torch.backends.mps.is_available():
    DISPOSITIVO = 'mps'
else:
    DISPOSITIVO = 'cpu'


class EmbeddingClassifier(ClassifierMixin, BaseEstimator):
    """
    Clasificador de reviews con una red de embeddings estáticos (MLP o RNN), envuelta con skorch.
    """

    def __init__(self, red, matriz, parametros):
        """
        Solo guarda los parámetros (contrato de scikit-learn); la red se crea en fit().

        Parámetros:
            red (clase de torch.nn.Module): clase de la red, MLP o RNN (sin instanciar).
            matriz (np.ndarray): matriz de embeddings (palabras x dimensión) del fold, de
                embeddings.matriz_embeddings().
            parametros (dict): hiperparámetros de la red, p. ej. {'entrenable': True,
                'resumen': 'media'}.
        """
        self.red = red
        self.matriz = matriz
        self.parametros = parametros

    def fit(self, X, y, X_val, y_val):
        """
        Entrena la red. Se para cuando la pérdida en validación deja de bajar (early stopping).

        Parámetros:
            X (np.ndarray): matriz (reviews x longitud) de índices de entrenamiento
                (Vectorizador.transform).
            y (array de str): clase de cada review de entrenamiento.
            X_val (np.ndarray): matriz de índices de validación.
            y_val (array de str): clase de cada review de validación.

        Devuelve:
            EmbeddingClassifier: el propio clasificador, ya entrenado.
        """
        # PyTorch necesita las clases como números: 'negativas' -> 0, 'neutras' -> 1, 'positivas' -> 2
        self.classes_ = np.unique(y)
        y = np.searchsorted(self.classes_, y)
        y_val = np.searchsorted(self.classes_, y_val)

        # Pesos de las clases ('balanced', como el mejor modelo de la P2)
        pesos = compute_class_weight('balanced', classes=np.unique(y), y=y)

        self.modelo_ = NeuralNetClassifier(
            self.red,
            module__matriz_embeddings=self.matriz,   # module__x -> argumento x de la red
            module__n_clases=len(self.classes_),
            **{'module__' + k: v for k, v in self.parametros.items()},
            criterion=torch.nn.CrossEntropyLoss,
            criterion__weight=torch.tensor(pesos, dtype=torch.float32),
            optimizer=torch.optim.Adam,
            lr=0.001,
            max_epochs=20,
            batch_size=64,
            iterator_train__shuffle=True,
            train_split=predefined_split(Dataset(X_val, y_val)),
            callbacks=[EarlyStopping(patience=3, load_best=True)],
            device=DISPOSITIVO,
        )
        self.modelo_.fit(X, y)
        return self

    def predict(self, X):
        """
        Parámetros:
            X (np.ndarray): matriz (reviews x longitud) de índices.

        Devuelve:
            np.ndarray: la clase predicha ('negativas', 'neutras' o 'positivas') de cada review.
        """
        return self.classes_[self.modelo_.predict(X)]


class RedBert(torch.nn.Module):
    """BERT preentrenado con una capa de clasificación encima (la añade Hugging Face)."""

    def __init__(self, nombre, n_clases):
        """
        Parámetros:
            nombre (str): modelo de Hugging Face, p. ej. 'prajjwal1/bert-tiny'.
            n_clases (int): número de clases (3).
        """
        super().__init__()
        # Clase explícita: el config de bert-tiny no trae model_type.
        # ignore_mismatched_sizes: si el modelo ya traía una capa de salida con otro número de clases
        # (p. ej. 2 en el BERT de sentimiento de SST-2), se sustituye por una nueva de n_clases.
        self.bert = BertForSequenceClassification.from_pretrained(nombre, num_labels=n_clases,
                                                                  ignore_mismatched_sizes=True)

    def forward(self, input_ids, attention_mask):
        """
        Parámetros:
            input_ids (torch.Tensor): índices de las subpalabras (reviews x longitud).
            attention_mask (torch.Tensor): 1 en las subpalabras reales y 0 en el relleno.

        Devuelve:
            torch.Tensor: logits (reviews x n_clases).
        """
        return self.bert(input_ids=input_ids, attention_mask=attention_mask).logits


class BertClassifier(ClassifierMixin, BaseEstimator):
    """
    Ajuste fino de BERT: se entrenan todos sus pesos (no solo la capa de salida) con nuestras
    reviews. Recibe los textos tal cual: el tokenizador de BERT los parte en subpalabras.
    """

    def __init__(self, nombre='prajjwal1/bert-tiny', longitud=128, lr=0.0001):
        """
        Solo guarda los parámetros (contrato de scikit-learn); BERT se carga en fit().

        Parámetros:
            nombre (str): modelo de Hugging Face. Por defecto, 'prajjwal1/bert-tiny' (2 capas,
                4,4 millones de parámetros).
            longitud (int): subpalabras por review; las demás se cortan. Por defecto, 128.
            lr (float): tasa de aprendizaje (learning rate) de AdamW. Por defecto, 0.0001.
        """
        self.nombre = nombre
        self.longitud = longitud
        self.lr = lr

    def _tokenizar(self, textos):
        """
        Parámetros:
            textos (lista de str): reviews sin tokenizar.

        Devuelve:
            dict: input_ids y attention_mask, tensores (reviews x longitud).
        """
        t = self.tokenizador_(list(textos), max_length=self.longitud, padding='max_length',
                              truncation=True, return_tensors='pt')
        return {'input_ids': t['input_ids'], 'attention_mask': t['attention_mask']}

    def fit(self, X, y, X_val, y_val):
        """
        Ajusta BERT. Se para cuando la pérdida en validación deja de bajar (early stopping).

        Parámetros:
            X (lista de str): textos de entrenamiento.
            y (array de str): clase de cada review de entrenamiento.
            X_val (lista de str): textos de validación.
            y_val (array de str): clase de cada review de validación.

        Devuelve:
            BertClassifier: el propio clasificador, ya ajustado.
        """
        self.tokenizador_ = BertTokenizer.from_pretrained(self.nombre)   # bert-tiny solo trae vocab.txt (AutoTokenizer falla en transformers 5)
        self.classes_ = np.unique(y)
        y = np.searchsorted(self.classes_, y)
        y_val = np.searchsorted(self.classes_, y_val)
        pesos = compute_class_weight('balanced', classes=np.unique(y), y=y)

        self.modelo_ = NeuralNetClassifier(
            RedBert,
            module__nombre=self.nombre,
            module__n_clases=len(self.classes_),
            criterion=torch.nn.CrossEntropyLoss,
            criterion__weight=torch.tensor(pesos, dtype=torch.float32),
            optimizer=torch.optim.AdamW,
            lr=self.lr,             # pequeña: los pesos de BERT ya vienen entrenados
            max_epochs=5,
            batch_size=32,
            iterator_train__shuffle=True,
            train_split=predefined_split(Dataset(self._tokenizar(X_val), y_val)),
            callbacks=[EarlyStopping(patience=2, load_best=True)],
            device=DISPOSITIVO,
        )
        self.modelo_.fit(self._tokenizar(X), y)
        return self

    def predict(self, X):
        """
        Parámetros:
            X (lista de str): textos de las reviews.

        Devuelve:
            np.ndarray: la clase predicha ('negativas', 'neutras' o 'positivas') de cada review.
        """
        return self.classes_[self.modelo_.predict(self._tokenizar(X))]
