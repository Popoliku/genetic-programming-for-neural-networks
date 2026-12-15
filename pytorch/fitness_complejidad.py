from evolution import Evaluador


def calcular_c_ref(n_entrada, n_salida, h_ref=3):
    """Calcula la complejidad estructural de referencia."""
    return h_ref * (n_entrada + n_salida)


class EvaluadorComplejidad(Evaluador):
    """
    Evaluador que incorpora una penalización por
    complejidad estructural en la función de fitness.

    fitness = (1 - accuracy_val) + lambda_size * (C_A / C_ref)
    """

    def __init__(
        self,
        *args,
        lambda_size=0.01,
        c_ref=100,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.lambda_size = lambda_size
        self.c_ref = c_ref

    def resultado(self, tree):

        res = super().resultado(tree).copy()

        complejidad = res["c_a"] / self.c_ref

        res["fitness_original"] = res["fitness"]

        res["fitness"] = (
            res["fitness_original"]
            + self.lambda_size * complejidad
        )

        return res
