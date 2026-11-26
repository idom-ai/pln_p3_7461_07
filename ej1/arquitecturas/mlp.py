"""
mlp.py - Perceptrón multicapa sobre el embedding de documento (media de los embeddings de palabra).

    índices -> Embedding (GloVe) -> media de las palabras -> Linear + ReLU + Dropout -> Linear (logits)
"""
import torch
from torch import nn


class MLP(nn.Module):

    def __init__(self, matriz_embeddings, n_clases, entrenable=False, neuronas=128, dropout=0.5):
        super().__init__()
        
        self.embedding = nn.Embedding.from_pretrained(torch.tensor(matriz_embeddings),
                                                         freeze=not entrenable, padding_idx=0)
        self.oculta = nn.Linear(matriz_embeddings.shape[1], neuronas)
        self.dropout = nn.Dropout(dropout)
        self.salida = nn.Linear(neuronas, n_clases)

    def forward(self, X):
        # X: (reviews x longitud) con los índices de las palabras; 0 = relleno

        E = self.embedding(X)
        mascara = (X != 0).unsqueeze(-1).float() 
        doc = (E * mascara).sum(dim=1) / mascara.sum(dim=1).clamp(min=1) 
        return self.salida(self.dropout(torch.relu(self.oculta(doc))))
