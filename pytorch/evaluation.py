from typing import Dict, Sequence, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from decoder import RedDecodificada, complejidad_conexiones
from fitness import train


def preparar_tensores_con_test(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 42,
    val_size: float = 0.2,
    test_size: float = 0.2,
):
    """
    Divide X e y de forma estratificada en train, val y test (por defecto 60/20/20),
    estandariza con StandardScaler ajustado solo en train y convierte a tensores float32.

    Devuelve:
        datos = (X_tr, y_tr, X_val, y_val) -> mismo formato que preparar_tensores, para la evolución
        test  = (X_test, y_test)           -> solo se usa al final, con la mejor red
    """
    y_oh = OneHotEncoder(sparse_output=False).fit_transform(y.reshape(-1, 1))

    # primero se aparta el test; después se divide el resto en train y val
    X_resto, X_test, y_resto, y_test, cls_resto, _ = train_test_split(
        X, y_oh, y, test_size=test_size, random_state=seed, stratify=y
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_resto, y_resto, test_size=val_size / (1 - test_size), random_state=seed, stratify=cls_resto
    )

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # .tolist() evita incompatibilidades entre NumPy 2.x y builds de PyTorch con NumPy 1.x
    X_tr, y_tr, X_val, y_val, X_test, y_test = (
        torch.tensor(arr.tolist(), dtype=torch.float32)
        for arr in (X_tr, y_tr, X_val, y_val, X_test, y_test)
    )
    return (X_tr, y_tr, X_val, y_val), (X_test, y_test)


def precision(modelo, X: torch.Tensor, y: torch.Tensor) -> float:
    modelo.eval()
    with torch.no_grad():
        pred = torch.argmax(modelo(X), dim=1)
    return float((pred == torch.argmax(y, dim=1)).float().mean().item())


def evaluar_en_test(
    capas: Sequence[int],
    datos: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    test: Tuple[torch.Tensor, torch.Tensor],
    epocas: int = 140,
    lr: float = 0.025,
    loss_type: str = "mse",
    repeticiones: int = 5,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Evalúa en test una arquitectura ya elegida por la evolución.

    Igual que en el fitness, se usa el modelo de la época con mejor precisión en validación:
    se entrena una vez para encontrar esa época y se reentrena con la misma semilla hasta ella.
    Se repite con varias semillas (pesos iniciales distintos) y se dan media y desviación.
    """
    X_test, y_test = test
    accs_val, accs_test = [], []

    for r in range(repeticiones):
        torch.manual_seed(seed + r)
        history = train(RedDecodificada(capas), datos, epocas=epocas, lr=lr, loss_type=loss_type)
        mejor_epoca = int(np.argmax(history["val_accuracy"])) + 1

        torch.manual_seed(seed + r)
        modelo = RedDecodificada(capas)
        train(modelo, datos, epocas=mejor_epoca, lr=lr, loss_type=loss_type)

        accs_val.append(precision(modelo, datos[2], datos[3]))
        accs_test.append(precision(modelo, X_test, y_test))

    return {
        "capas": list(capas),
        "c_a": int(complejidad_conexiones(capas)),
        "val_acc_media": float(np.mean(accs_val)),
        "test_acc_media": float(np.mean(accs_test)),
        "test_acc_std": float(np.std(accs_test)),
        "test_accs": accs_test,
    }
