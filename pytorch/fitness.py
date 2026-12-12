from typing import Dict, List, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from decoder import RedDecodificada, complejidad_conexiones

torch.set_num_threads(1)


def preparar_tensores(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 42,
    val_size: float = 0.2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Divide X e y de forma estratificada en train y val, estandariza con StandardScaler
    ajustado solo en train y convierte los arreglos a tensores PyTorch float32.
    """
    y_oh = OneHotEncoder(sparse_output=False).fit_transform(y.reshape(-1, 1))

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y_oh, test_size=val_size, random_state=seed, stratify=y
    )

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_val = scaler.transform(X_val)

    # .tolist() evita incompatibilidades entre NumPy 2.x y builds de PyTorch con NumPy 1.x
    tensores = tuple(
        torch.tensor(arr.tolist(), dtype=torch.float32)
        for arr in (X_tr, y_tr, X_val, y_val)
    )
    return tensores  # type: ignore[return-value]


def train(
    modelo: nn.Module,
    datos: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    epocas: int = 140,
    lr: float = 0.025,
    loss_type: str = "mse",
) -> Dict[str, List[float]]:
    """
    Entrena el modelo en PyTorch (full-batch) y registra las métricas por época
    en un diccionario equivalente a `history.history` de Keras:
    {'loss', 'val_loss', 'accuracy', 'val_accuracy'}.
    """
    X_tr, y_tr, X_val, y_val = datos
    optimizador = torch.optim.Adam(modelo.parameters(), lr=lr)

    y_tr_cls = torch.argmax(y_tr, dim=1)
    y_val_cls = torch.argmax(y_val, dim=1)

    if loss_type == "ce":
        criterio: nn.Module = nn.CrossEntropyLoss()
        target_tr = y_tr_cls
        target_val = y_val_cls
    else:
        criterio = nn.MSELoss()
        target_tr = y_tr
        target_val = y_val

    history: Dict[str, List[float]] = {
        "loss": [],
        "val_loss": [],
        "accuracy": [],
        "val_accuracy": [],
    }

    for _ in range(epocas):
        modelo.train()
        optimizador.zero_grad()
        salida_tr = modelo(X_tr)
        perdida_tr = criterio(salida_tr, target_tr)
        perdida_tr.backward()
        optimizador.step()

        modelo.eval()
        with torch.no_grad():
            acc_tr = (y_tr_cls == torch.argmax(salida_tr, dim=1)).float().mean().item()
            salida_val = modelo(X_val)
            perdida_val = criterio(salida_val, target_val).item()
            acc_val = (y_val_cls == torch.argmax(salida_val, dim=1)).float().mean().item()

        history["loss"].append(float(perdida_tr.item()))
        history["val_loss"].append(float(perdida_val))
        history["accuracy"].append(float(acc_tr))
        history["val_accuracy"].append(float(acc_val))

    return history


def entrenar_y_evaluar(
    capas: Sequence[int],
    datos: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    epocas: int = 140,
    lr: float = 0.025,
    loss_type: str = "mse",
) -> Dict[str, object]:
    """
    Construye, entrena y evalúa una arquitectura usando únicamente train y validación:
        fitness = 1.0 - max(history['val_accuracy'])
    """
    c_a = complejidad_conexiones(capas)

    modelo = RedDecodificada(capas)
    history = train(modelo, datos, epocas=epocas, lr=lr, loss_type=loss_type)

    best_val_acc = max(history["val_accuracy"])
    fit = 1.0 - best_val_acc

    return {
        "fitness": float(fit),
        "best_val_acc": float(best_val_acc),
        "err_val": float(min(history["val_loss"])),
        "c_a": int(c_a),
        "capas": list(capas),
        "history": history,
        "model": modelo,
    }


def fitness(
    model: nn.Module,
    datos: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    epocas: int = 140,
    lr: float = 0.025,
    loss_type: str = "mse",
) -> float:
    """
    Calcula el fitness de un modelo decodificado como:
        1.0 - max(history['val_accuracy'])
    """
    history = train(model, datos, epocas=epocas, lr=lr, loss_type=loss_type)
    return float(1.0 - max(history["val_accuracy"]))