from typing import Any, List, Sequence
import torch
import torch.nn as nn

torch.set_num_threads(1)


class RedDecodificada(nn.Module):
    """Red neuronal MLP generada dinámicamente a partir de una lista de tamaños de capa."""

    def __init__(self, capas: Sequence[int]):
        super().__init__()
        if len(capas) < 2:
            raise ValueError(f"Se requieren al menos capas de entrada y salida, recibido: {capas}")

        modulos: List[nn.Module] = []
        for j in range(len(capas) - 1):
            modulos.append(nn.Linear(capas[j], capas[j + 1]))
            if j < len(capas) - 2:
                modulos.append(nn.ReLU())
        self.red = nn.Sequential(*modulos)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.red(x)


def sentence(tree: Any) -> List[Any]:
    """Extrae la secuencia de tokens terminales (hojas) de un árbol de derivación."""
    if not isinstance(tree, tuple):
        return [tree]
    return [leaf for child in tree[1] for leaf in sentence(child)]


def obtener_palabra(tree: Any) -> str:
    """Devuelve la cadena concatenada de terminales (fenotipo simbólico) del árbol."""
    return "".join(str(tok) for tok in sentence(tree))


def architecture(tokens: Sequence[Any], hidden_multiplier: int = 1) -> List[int]:
    """
    Convierte una lista de tokens en una lista con el tamaño de cada capa [n_in, ..., n_out].
    """
    if hidden_multiplier < 1:
        raise ValueError("hidden_multiplier debe ser un entero >= 1.")

    layer_sizes: List[int] = []
    count = 0
    for tok in tokens:
        if tok == "/":
            layer_sizes.append(count)
            count = 0
        else:
            count += 1
    layer_sizes.append(count)

    if len(layer_sizes) < 2:
        raise ValueError(f"La arquitectura debe tener al menos entrada y salida: {layer_sizes}")
    if any(size <= 0 for size in layer_sizes):
        raise ValueError(f"Todas las capas deben tener al menos 1 neurona: {layer_sizes}")

    for i in range(1, len(layer_sizes) - 1):
        layer_sizes[i] *= hidden_multiplier

    return layer_sizes


def complejidad_conexiones(capas: Sequence[int]) -> int:
    """Calcula el número total de conexiones sinápticas C_A = sum(L_j * L_{j+1})."""
    return sum(capas[j] * capas[j + 1] for j in range(len(capas) - 1))


def build_model(layer_sizes: Sequence[int]) -> RedDecodificada:
    """Construye una red PyTorch a partir de una lista de tamaños de capa."""
    return RedDecodificada(layer_sizes)


def decode(tree: Any, hidden_multiplier: int = 1) -> RedDecodificada:
    """Decodifica un árbol gramatical directamente en un modelo PyTorch ligero."""
    tokens = sentence(tree)
    layer_sizes = architecture(tokens, hidden_multiplier=hidden_multiplier)
    return build_model(layer_sizes)
