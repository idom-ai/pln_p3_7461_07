"""
rnn.py - Red recurrente LSTM (opcionalmente bidireccional).

    índices -> Embedding (GloVe o Word2Vec) -> LSTM -> resumen -> Dropout -> Linear (logits)

La LSTM lee las palabras en orden y da un vector (estado oculto) por palabra. El embedding de
documento se obtiene de dos formas:
  - 'ultimo':   el estado oculto al final de la review (con bidireccional, el final de cada
                dirección, concatenados). Toda la review tiene que caber en ese vector.
  - 'atencion': una media ponderada de los estados de todas las palabras. Los pesos los aprende la
                red (una capa lineal puntúa cada palabra y softmax convierte las puntuaciones en
                pesos que suman 1), así que puede fijarse en las palabras que deciden la clase
                aunque estén al principio de una review larga.
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class RNN(nn.Module):
    """Red recurrente con una capa LSTM sobre los embeddings de palabra."""

    def __init__(self, matriz_embeddings, n_clases, entrenable=False, bidireccional=False,
                 resumen='ultimo', unidades=64, dropout=0.3):
        """
        Parámetros:
            matriz_embeddings (np.ndarray): matriz (palabras x dimensión) con la que se inicializa
                la capa Embedding.
            n_clases (int): número de clases (3).
            entrenable (bool): si es True, los embeddings se ajustan al entrenar; si es False, se
                quedan congelados. Por defecto, False.
            bidireccional (bool): si es True, la LSTM lee también de derecha a izquierda. Por
                defecto, False.
            resumen (str): embedding de documento: 'ultimo' (último estado oculto) o 'atencion'.
                Por defecto, 'ultimo'.
            unidades (int): unidades de la LSTM (tamaño del estado oculto). Por defecto, 64.
            dropout (float): probabilidad de dropout antes de la capa de salida. Por defecto, 0.3.
        """
        super().__init__()
        self.bidireccional = bidireccional
        self.resumen = resumen
        self.embedding = nn.Embedding.from_pretrained(torch.tensor(matriz_embeddings),
                                                      freeze=not entrenable, padding_idx=0)
        self.lstm = nn.LSTM(matriz_embeddings.shape[1], unidades,
                            batch_first=True, bidirectional=bidireccional)
        # Si es bidireccional, cada palabra tiene dos estados (uno por dirección) concatenados
        dimension = unidades * (2 if bidireccional else 1)
        self.atencion = nn.Linear(dimension, 1)    # puntuación de cada palabra (solo con 'atencion')
        self.dropout = nn.Dropout(dropout)
        self.salida = nn.Linear(dimension, n_clases)

    def forward(self, X):
        """
        Parámetros:
            X (torch.Tensor): índices de las palabras (reviews x longitud); 0 = relleno (siempre
                al final).

        Devuelve:
            torch.Tensor: logits (reviews x n_clases).
        """
        E = self.embedding(X)                                   # (reviews x longitud x dim)
        # Para que la LSTM se pare en la última palabra real y no lea el relleno
        longitudes = (X != 0).sum(dim=1).clamp(min=1).cpu()
        E = pack_padded_sequence(E, longitudes, batch_first=True, enforce_sorted=False)
        salidas, (h, _) = self.lstm(E)

        if self.resumen == 'ultimo':
            # h: (direcciones, reviews, unidades); h[-1] = hacia delante
            # (con bidireccional: h[-2] = hacia delante, h[-1] = hacia atrás)
            doc = torch.cat([h[-2], h[-1]], dim=1) if self.bidireccional else h[-1]
        else:
            # Estados de todas las palabras: (reviews x longitud x dimension), con 0 en el relleno
            salidas, _ = pad_packed_sequence(salidas, batch_first=True, total_length=X.shape[1])
            puntuaciones = self.atencion(salidas).squeeze(-1)  # (reviews x longitud)
            mascara = X != 0
            mascara[:, 0] = True                               # una review vacía tiene al menos una posición
            puntuaciones = puntuaciones.masked_fill(~mascara, float('-inf'))   # el relleno pesa 0
            pesos = torch.softmax(puntuaciones, dim=1)
            doc = (pesos.unsqueeze(-1) * salidas).sum(dim=1)
        return self.salida(self.dropout(doc))
