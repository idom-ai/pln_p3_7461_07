"""
keras_classifier.py - EJERCICIO 1 (y 2): clasificación de polaridad con redes neuronales.

(El nombre lo impone el enunciado; la implementación es con PyTorch, que el enunciado permite.)

Contenido:
    1. Utilidades de texto: tokenizar, construir vocabulario, pasar textos a índices.
    2. Embeddings estáticos: matriz de embeddings a partir de GloVe/Word2Vec/FastText.
    3. Dataset + collate (padding por batch).
    4. Modelos:
         - MLPClassifier: embedding de documento (media/suma de embeddings de palabra) -> MLP
         - RNNClassifier: embeddings de palabra -> LSTM/GRU (bi, apilada) -> lineal
    5. NeuralSentimentClassifier: envoltorio con fit / predict / early stopping, al estilo sklearn.
    6. (Ejercicio 2) BertSentimentClassifier -> se añadirá más adelante.
"""
import re
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset

PAD, UNK = '<pad>', '<unk>'
PAD_IDX, UNK_IDX = 0, 1


# =====================================================================================
# 1. TEXTO -> ÍNDICES
# =====================================================================================

def tokenizar(texto):
    """
    Pasa un texto a lista de tokens en minúsculas.

    Ojo: GloVe (wiki-gigaword) está en minúsculas y separa la puntuación ("don't" -> "do", "n't").
    Cuanto más se parezca vuestra tokenización a la del embedding, más cobertura tendréis.
    """
    # TODO: tokenizar. Opción simple: re.findall(r"[a-z0-9']+|[!?.,]", texto.lower())
    #       Opción "buena": nltk.word_tokenize(texto.lower())
    raise NotImplementedError


class Vocabulario:
    """Mapa palabra <-> índice construido SOLO con el conjunto de entrenamiento."""

    def __init__(self, min_freq=2, max_size=None):
        self.min_freq = min_freq
        self.max_size = max_size
        self.itos = [PAD, UNK]       # índice -> palabra
        self.stoi = {PAD: PAD_IDX, UNK: UNK_IDX}  # palabra -> índice

    def fit(self, textos_tokenizados):
        # TODO: contar frecuencias con Counter sobre todos los tokens de train,
        #       quedarse con las que tengan freq >= min_freq (y como mucho max_size, las más
        #       frecuentes) y añadirlas a itos / stoi.
        raise NotImplementedError
        return self

    def encode(self, tokens, max_len=None):
        # TODO: devolver la lista de índices (UNK_IDX si la palabra no está).
        #       Si max_len no es None, truncar. (Pista: en reseñas, la opinión suele estar
        #       al principio Y al final; truncar por el final es lo normal, pero podéis probar.)
        raise NotImplementedError

    def __len__(self):
        return len(self.itos)


# =====================================================================================
# 2. EMBEDDINGS ESTÁTICOS PREENTRENADOS
# =====================================================================================

def cargar_embeddings(nombre='glove-wiki-gigaword-100'):
    """
    Carga unos embeddings preentrenados como gensim KeyedVectors.

    Nombres útiles de gensim.downloader:
        'glove-wiki-gigaword-100' (~130MB, 400k palabras, dim 100)  <- recomendado para empezar
        'glove-wiki-gigaword-300', 'fasttext-wiki-news-subwords-300', 'word2vec-google-news-300' (1.6GB)
    """
    # TODO: import gensim.downloader as api ; return api.load(nombre)
    raise NotImplementedError


def matriz_embeddings(vocab, kv):
    """
    Construye la matriz (len(vocab), dim) que inicializa nn.Embedding.

    - Fila PAD_IDX: ceros.
    - Palabras que están en kv: su vector.
    - Palabras fuera de kv (OOV): vector aleatorio pequeño (p. ej. N(0, 0.1)) o ceros.

    Devuelve:
        (torch.FloatTensor, float): la matriz y la cobertura (% del vocabulario encontrado en kv).
        La cobertura conviene ponerla en el informe.
    """
    # TODO
    raise NotImplementedError


# =====================================================================================
# 3. DATASET
# =====================================================================================

class ReviewsDataset(Dataset):
    """Guarda las reseñas ya codificadas (listas de índices) y sus etiquetas (enteros)."""

    def __init__(self, secuencias, etiquetas):
        self.secuencias = [torch.tensor(s, dtype=torch.long) for s in secuencias]
        self.etiquetas = torch.tensor(etiquetas, dtype=torch.long)

    def __len__(self):
        return len(self.etiquetas)

    def __getitem__(self, i):
        return self.secuencias[i], self.etiquetas[i]


def collate(batch):
    """
    Junta un batch de secuencias de longitud variable:
        x       (B, L_max) rellenado con PAD_IDX
        lengths (B,)       longitud real de cada secuencia (la RNN y la media la necesitan)
        y       (B,)
    """
    secuencias, etiquetas = zip(*batch)
    # Las reseñas vacías tras tokenizar darían longitud 0 y pack_padded_sequence falla:
    secuencias = [s if len(s) > 0 else torch.tensor([UNK_IDX]) for s in secuencias]
    lengths = torch.tensor([len(s) for s in secuencias])
    x = pad_sequence(secuencias, batch_first=True, padding_value=PAD_IDX)
    return x, lengths, torch.stack(etiquetas)


# =====================================================================================
# 4. MODELOS
# =====================================================================================

def _capa_embedding(pesos, congelar):
    """nn.Embedding inicializada con los embeddings preentrenados."""
    return nn.Embedding.from_pretrained(pesos, freeze=congelar, padding_idx=PAD_IDX)


class MLPClassifier(nn.Module):
    """
    Perceptrón multicapa sobre el EMBEDDING DE DOCUMENTO.

        x (B, L) -> Embedding -> (B, L, D) -> agregación (media / suma / max) -> (B, D)
                 -> [Linear -> ReLU -> Dropout] x n_capas -> Linear -> (B, n_clases)

    La agregación es la "primera capa tras la entrada" de la que habla el enunciado.
    IMPORTANTE: la media debe ignorar el padding (si no, las reseñas cortas quedan "diluidas").
    """

    def __init__(self, pesos, n_clases=3, hidden=(128,), dropout=0.3, agregacion='mean', congelar=True):
        super().__init__()
        self.agregacion = agregacion
        self.embedding = _capa_embedding(pesos, congelar)
        dim = pesos.shape[1]
        # TODO: construir las capas ocultas con nn.Sequential a partir de la tupla `hidden`
        #       y la capa de salida (sin softmax: CrossEntropyLoss ya lo incluye).
        raise NotImplementedError

    def doc_embedding(self, x, lengths):
        """(B, L) -> (B, D). Agregación enmascarada."""
        emb = self.embedding(x)                       # (B, L, D)
        mascara = (x != PAD_IDX).unsqueeze(-1).float()  # (B, L, 1)
        # TODO: según self.agregacion:
        #   'sum'  -> suma de emb * mascara sobre L
        #   'mean' -> suma / lengths
        #   'max'  -> max sobre L poniendo -inf (o un número muy negativo) en el padding
        raise NotImplementedError

    def forward(self, x, lengths):
        # TODO: doc_embedding -> capas -> logits
        raise NotImplementedError


class RNNClassifier(nn.Module):
    """
    Red recurrente sobre la secuencia de embeddings de palabra.

        x (B, L) -> Embedding -> LSTM/GRU (n_capas, bidireccional opcional)
                 -> representación de la secuencia -> Dropout -> Linear -> (B, n_clases)

    Representación de la secuencia: el último estado oculto h_n (concatenando las dos
    direcciones si es bidireccional). Usar pack_padded_sequence para que la RNN no "lea" el padding.
    """

    def __init__(self, pesos, n_clases=3, hidden=128, n_capas=1, tipo='lstm',
                 bidireccional=True, dropout=0.3, congelar=True):
        super().__init__()
        self.tipo = tipo
        self.bidireccional = bidireccional
        self.embedding = _capa_embedding(pesos, congelar)
        dim = pesos.shape[1]
        # TODO: self.rnn = nn.LSTM(...) o nn.GRU(...) con batch_first=True,
        #       num_layers=n_capas, bidirectional=bidireccional,
        #       dropout=dropout if n_capas > 1 else 0
        # TODO: self.dropout y self.salida = nn.Linear(hidden * (2 si bi, 1 si no), n_clases)
        raise NotImplementedError

    def forward(self, x, lengths):
        emb = self.embedding(x)
        empaquetado = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        # TODO: pasar por self.rnn. Ojo: LSTM devuelve (out, (h_n, c_n)); GRU devuelve (out, h_n).
        #       h_n tiene forma (n_capas * n_direcciones, B, hidden).
        #       Última capa: h_n[-1] (adelante) y h_n[-2] (atrás, si bidireccional) -> concatenar.
        raise NotImplementedError


# =====================================================================================
# 5. ENVOLTORIO DE ENTRENAMIENTO
# =====================================================================================

class NeuralSentimentClassifier:
    """
    Entrena cualquiera de los modelos anteriores con interfaz parecida a sklearn.

    Uso:
        clf = NeuralSentimentClassifier(lambda: MLPClassifier(pesos), clases=['negativas', 'neutras', 'positivas'])
        clf.fit(X_train_idx, y_train, X_val_idx, y_val)
        y_pred = clf.predict(X_test_idx)

    `crear_modelo` es una función sin argumentos que devuelve el nn.Module (así cada
    configuración del grid crea su modelo desde cero).
    """

    def __init__(self, crear_modelo, clases, epochs=20, batch_size=64, lr=1e-3,
                 weight_decay=0.0, class_weight='balanced', paciencia=3, device=None, semilla=42):
        self.crear_modelo = crear_modelo
        self.clases = list(clases)
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.class_weight = class_weight
        self.paciencia = paciencia
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.semilla = semilla
        self.historial_ = []   # una entrada por época: {'epoch', 'train_loss', 'val_loss', 'val_f1_macro'}

    # ---- utilidades -----------------------------------------------------------------
    def _a_indices(self, y):
        return [self.clases.index(c) for c in y]

    def _loader(self, X, y, shuffle):
        return DataLoader(ReviewsDataset(X, y), batch_size=self.batch_size,
                          shuffle=shuffle, collate_fn=collate)

    def _pesos_clase(self, y_idx):
        """Pesos para CrossEntropyLoss. El corpus está MUY desbalanceado (~84% positivas)."""
        if self.class_weight is None:
            return None
        # TODO: 'balanced' -> n_total / (n_clases * n_de_cada_clase)
        #       (sklearn.utils.class_weight.compute_class_weight lo hace por vosotros)
        raise NotImplementedError

    # ---- entrenamiento --------------------------------------------------------------
    def fit(self, X_train, y_train, X_val, y_val):
        torch.manual_seed(self.semilla)
        np.random.seed(self.semilla)

        y_tr, y_va = self._a_indices(y_train), self._a_indices(y_val)
        train_dl = self._loader(X_train, y_tr, shuffle=True)
        val_dl = self._loader(X_val, y_va, shuffle=False)

        self.model_ = self.crear_modelo().to(self.device)
        pesos = self._pesos_clase(y_tr)
        self.criterio_ = nn.CrossEntropyLoss(weight=pesos.to(self.device) if pesos is not None else None)
        optim = torch.optim.Adam(
            [p for p in self.model_.parameters() if p.requires_grad],
            lr=self.lr, weight_decay=self.weight_decay)

        mejor_f1, mejor_estado, sin_mejora = -1.0, None, 0
        for epoch in range(1, self.epochs + 1):
            # TODO: bucle de entrenamiento de una época:
            #   self.model_.train()
            #   for x, lengths, y in train_dl:
            #       mover a self.device, optim.zero_grad(), logits = self.model_(x, lengths),
            #       loss = self.criterio_(logits, y), loss.backward(),
            #       (opcional) nn.utils.clip_grad_norm_(..., 1.0)  <- ayuda mucho con RNN
            #       optim.step(), acumular loss
            train_loss = None

            # TODO: evaluar en validación con self._evaluar(val_dl) -> (val_loss, val_f1)
            val_loss, val_f1 = None, None

            self.historial_.append({'epoch': epoch, 'train_loss': train_loss,
                                    'val_loss': val_loss, 'val_f1_macro': val_f1})
            print(f'  época {epoch:2d}  train_loss={train_loss}  val_loss={val_loss}  val_f1={val_f1}')

            # TODO: early stopping sobre val_f1 (F1 macro, la misma métrica que en la P2):
            #   si mejora -> guardar copia de state_dict (copy.deepcopy o {k: v.clone()}) y sin_mejora = 0
            #   si no     -> sin_mejora += 1 ; si sin_mejora >= self.paciencia: break

        # TODO: restaurar el mejor estado: self.model_.load_state_dict(mejor_estado)
        self.mejor_val_f1_ = mejor_f1
        return self

    @torch.no_grad()
    def _evaluar(self, dl):
        """Devuelve (loss media, f1_macro) sobre un DataLoader."""
        # TODO: self.model_.eval(); recorrer dl acumulando loss y predicciones (argmax);
        #       f1_score(y_true, y_pred, average='macro')
        raise NotImplementedError

    @torch.no_grad()
    def predict(self, X):
        """Devuelve las etiquetas predichas (como strings, igual que en la P2)."""
        dl = self._loader(X, [0] * len(X), shuffle=False)
        # TODO: model_.eval(), argmax de logits por batch, y traducir índices -> self.clases
        raise NotImplementedError


# =====================================================================================
# 6. EJERCICIO 2 - BERT (más adelante)
# =====================================================================================
# class BertSentimentClassifier: ...
