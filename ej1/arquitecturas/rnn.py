"""
rnn.py - Red recurrente LSTM (opcionalmente bidireccional).

    índices -> Embedding (GloVe) -> LSTM -> último estado oculto -> Dropout -> Linear (logits)

El embedding de documento es el último estado oculto de la LSTM, que lee las palabras en orden.
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class RNN(nn.Module):

    def __init__(self, matriz_embeddings, n_clases, entrenable=False, bidireccional=False,
                 unidades=64, dropout=0.3):
        super().__init__()
        self.bidireccional = bidireccional
        self.embedding = nn.Embedding.from_pretrained(torch.tensor(matriz_embeddings),
                                                      freeze=not entrenable, padding_idx=0)
        self.lstm = nn.LSTM(matriz_embeddings.shape[1], unidades,
                            batch_first=True, bidirectional=bidireccional)
        self.dropout = nn.Dropout(dropout)
        # Si es bidireccional se concatenan los estados finales de las dos direcciones
        self.salida = nn.Linear(unidades * (2 if bidireccional else 1), n_clases)

    def forward(self, X):
        # X: (reviews x longitud) con los índices de las palabras; 0 = relleno (siempre al final)
        E = self.embedding(X)                                   # (reviews x longitud x dim)
        # Para que la LSTM se pare en la última palabra real y no lea el relleno
        longitudes = (X != 0).sum(dim=1).clamp(min=1).cpu()
        E = pack_padded_sequence(E, longitudes, batch_first=True, enforce_sorted=False)
        # h: (capas x direcciones, reviews, unidades); h[-1] = última capa, hacia delante
        # (con bidireccional: h[-2] = hacia delante, h[-1] = hacia atrás)
        _, (h, _) = self.lstm(E)
        doc = torch.cat([h[-2], h[-1]], dim=1) if self.bidireccional else h[-1]
        return self.salida(self.dropout(doc))
