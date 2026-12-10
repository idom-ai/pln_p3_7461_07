"""
mlp.py - Perceptrón multicapa sobre el embedding de documento.

    índices -> Embedding (GloVe o Word2Vec) -> resumen de las palabras -> Linear + ReLU + Dropout -> Linear (logits)

El embedding de documento resume en un solo vector los vectores de las palabras de la review:
  - 'media':        la media de los vectores (en cada dimensión, el valor medio de la review).
  - 'maximo':       el máximo de cada dimensión (lo más marcado de la review, p. ej. una palabra
                    muy negativa, aunque el resto sea neutro).
  - 'media_maximo': los dos concatenados (el doble de dimensiones).
"""
import torch
from torch import nn


class MLP(nn.Module):
    """Perceptrón multicapa con una capa oculta sobre el embedding de documento."""

    def __init__(self, matriz_embeddings, n_clases, entrenable=False, resumen='media', neuronas=128, dropout=0.5):
        """
        Parámetros:
            matriz_embeddings (np.ndarray): matriz (palabras x dimensión) con la que se inicializa
                la capa Embedding.
            n_clases (int): número de clases (3).
            entrenable (bool): si es True, los embeddings se ajustan al entrenar; si es False, se
                quedan congelados. Por defecto, False.
            resumen (str): embedding de documento: 'media', 'maximo' o 'media_maximo'. Por
                defecto, 'media'.
            neuronas (int): neuronas de la capa oculta. Por defecto, 128.
            dropout (float): probabilidad de dropout tras la capa oculta. Por defecto, 0.5.
        """
        super().__init__()
        self.resumen = resumen
        self.embedding = nn.Embedding.from_pretrained(torch.tensor(matriz_embeddings),
                                                      freeze=not entrenable, padding_idx=0)
        dimension = matriz_embeddings.shape[1] * (2 if resumen == 'media_maximo' else 1)
        self.oculta = nn.Linear(dimension, neuronas)
        self.dropout = nn.Dropout(dropout)
        self.salida = nn.Linear(neuronas, n_clases)

    def forward(self, X):
        """
        Parámetros:
            X (torch.Tensor): índices de las palabras (reviews x longitud); 0 = relleno.

        Devuelve:
            torch.Tensor: logits (reviews x n_clases).
        """
        E = self.embedding(X)                              # (reviews x longitud x dim)
        mascara = (X != 0).unsqueeze(-1)                   # True en las palabras reales

        # Media: solo de las palabras reales (el relleno no cuenta)
        media = (E * mascara).sum(dim=1) / mascara.sum(dim=1).clamp(min=1)
        # Máximo: el relleno se pone muy negativo para que nunca sea el máximo
        maximo = E.masked_fill(~mascara, -1e4).max(dim=1).values
        maximo = maximo.masked_fill(~mascara.any(dim=1), 0)   # review vacía: vector de ceros

        if self.resumen == 'media':
            doc = media
        elif self.resumen == 'maximo':
            doc = maximo
        else:
            doc = torch.cat([media, maximo], dim=1)
        return self.salida(self.dropout(torch.relu(self.oculta(doc))))
