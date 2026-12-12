from typing import Dict, Sequence, Tuple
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
    test_size: float = 0.2,
    val_size: float = 0.2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Divide X e y de forma estratificada en train/val/test, estandariza con StandardScaler
    ajustado solo en train y convierte los arreglos a tensores PyTorch float32.
    """
    y_oh = OneHotEncoder(sparse_output=False).fit_transform(y.reshape(-1, 1))

    X_tr, X_te, y_tr, y_te, y_tr_raw, _ = train_test_split(
        X, y_oh, y, test_size=test_size, random_state=seed, stratify=y
    )
    val_rel = val_size / (1.0 - test_size)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr, y_tr, test_size=val_rel, random_state=seed, stratify=y_tr_raw
    )

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_val = scaler.transform(X_val)
    X_te = scaler.transform(X_te)

    # .tolist() evita incompatibilidades entre NumPy 2.x y builds de PyTorch con NumPy 1.x
    tensores = tuple(
        torch.tensor(arr.tolist(), dtype=torch.float32)
        for arr in (X_tr, y_tr, X_val, y_val, X_te, y_te)
    )
    return tensores  # type: ignore[return-value]


def entrenar_y_evaluar(
    capas: Sequence[int],
    datos: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    alpha: float = 0.92,
    c_max: int = 1000,
    epocas: int = 140,
    lr: float = 0.025,
    loss_type: str = "mse",
) -> Dict[str, object]:
    """
    Entrena una arquitectura en full-batch con PyTorch y calcula el fitness multiobjetivo:
        fitness = alpha * error_val + (1 - alpha) * min(C_A / c_max, 1.5)
    """
    X_tr, y_tr, X_val, y_val, X_te, y_te = datos
    c_a = complejidad_conexiones(capas)

    modelo = RedDecodificada(capas)
    optimizador = torch.optim.Adam(modelo.parameters(), lr=lr)

    if loss_type == "ce":
        criterio = nn.CrossEntropyLoss()
        target_tr = torch.argmax(y_tr, dim=1)
        target_val = torch.argmax(y_val, dim=1)
        target_te = torch.argmax(y_te, dim=1)
    else:
        criterio = nn.MSELoss()
        target_tr = y_tr
        target_val = y_val
        target_te = y_te

    historial_loss = []
    historial_val_loss = []

    modelo.train()
    for _ in range(epocas):
        optimizador.zero_grad()
        salida = modelo(X_tr)
        perdida = criterio(salida, target_tr)
        perdida.backward()
        optimizador.step()
        historial_loss.append(float(perdida.item()))

    modelo.eval()
    with torch.no_grad():
        pred_val = modelo(X_val)
        err_val = float(criterio(pred_val, target_val).item())
        acc_val = float((torch.argmax(y_val, dim=1) == torch.argmax(pred_val, dim=1)).float().mean().item())

        pred_te = modelo(X_te)
        err_te = float(criterio(pred_te, target_te).item())
        acc_te = float((torch.argmax(y_te, dim=1) == torch.argmax(pred_te, dim=1)).float().mean().item())

    c_norm = min(c_a / float(c_max), 1.5)
    fit = alpha * err_val + (1.0 - alpha) * c_norm

    return {
        "fitness": float(fit),
        "err_val": err_val,
        "acc_val": acc_val,
        "err_test": err_te,
        "acc_test": acc_te,
        "c_a": int(c_a),
        "capas": list(capas),
        "loss_history": historial_loss,
        "model": modelo,
    }


def fitness(
    model: RedDecodificada,
    datos: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    alpha: float = 0.92,
    c_max: int = 1000,
    epocas: int = 140,
    lr: float = 0.025,
    loss_type: str = "mse",
) -> float:
    """Interfaz compatible con el flujo previo: devuelve únicamente el valor escalar de fitness."""
    capas = [m.in_features for m in model.red if isinstance(m, nn.Linear)]
    last_linear = [m for m in model.red if isinstance(m, nn.Linear)][-1]
    capas.append(last_linear.out_features)
    res = entrenar_y_evaluar(
        capas=capas,
        datos=datos,
        alpha=alpha,
        c_max=c_max,
        epocas=epocas,
        lr=lr,
        loss_type=loss_type,
    )
    return float(res["fitness"])
