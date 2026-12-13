import random
import time
from typing import Any, Dict, List, Tuple

from decoder import architecture, sentence, obtener_palabra
from fitness import entrenar_y_evaluar


class Evaluador:
    """
    Evalúa árboles con caché de arquitecturas: si una red con las mismas capas ya se
    entrenó (en esta o en otra generación), se reutiliza su resultado sin reentrenar.

    Devuelve como clave la tupla (fitness, C_A): a igual fitness, la red con menos
    conexiones se considera mejor (desempate por tamaño).
    """

    def __init__(self, datos, hidden_multiplier=1, epocas=140, lr=0.025, loss_type="mse"):
        self.datos = datos
        self.hidden_multiplier = hidden_multiplier
        self.epocas = epocas
        self.lr = lr
        self.loss_type = loss_type
        self.cache: Dict[Tuple[int, ...], Dict[str, Any]] = {}
        self.n_entrenamientos = 0

    def resultado(self, tree) -> Dict[str, Any]:
        capas = architecture(sentence(tree), hidden_multiplier=self.hidden_multiplier)
        clave = tuple(capas)
        if clave not in self.cache:
            res = entrenar_y_evaluar(
                capas=capas,
                datos=self.datos,
                epocas=self.epocas,
                lr=self.lr,
                loss_type=self.loss_type,
            )
            # no se guarda el modelo ni el history para no llenar la memoria
            res.pop("model", None)
            res.pop("history", None)
            self.cache[clave] = res
            self.n_entrenamientos += 1
        return self.cache[clave]

    def evaluate(self, population) -> List[Tuple[float, int]]:
        claves = []
        for tree in population:
            res = self.resultado(tree)
            claves.append((res["fitness"], res["c_a"]))
        return claves


class GGGP:
    """
    Bucle evolutivo de programación genética guiada por gramáticas:
        inicializar -> evaluar -> [selección -> cruce -> mutación -> evaluar -> reemplazo] x generaciones
    """

    def __init__(
        self,
        initializer,
        selector,
        crossover,
        mutation,
        replacement,
        evaluador,
        population_size=30,
        p_cross=1.0,
        p_mut=0.1,
        verbose=True,
    ):
        self.initializer = initializer
        self.selector = selector
        self.crossover = crossover
        self.mutation = mutation
        self.replacement = replacement
        self.evaluador = evaluador
        self.population_size = population_size
        self.p_cross = p_cross
        self.p_mut = p_mut
        self.verbose = verbose

    def offspring(self, population, fitnesses):
        padres = self.selector.select(population, fitnesses, self.population_size)
        hijos = []
        for i in range(0, len(padres) - 1, 2):
            p1, p2 = padres[i], padres[i + 1]
            if random.random() < self.p_cross:
                h1, h2 = self.crossover.cross(p1, p2)
            else:
                h1, h2 = p1, p2
            hijos.extend([h1, h2])
        if len(padres) % 2 == 1:
            hijos.append(padres[-1])

        return [self.mutation.mutate(h) if random.random() < self.p_mut else h for h in hijos]

    def registrar(self, gen, population, fitnesses, t0) -> Dict[str, Any]:
        best = min(range(len(population)), key=lambda i: fitnesses[i])
        res = self.evaluador.resultado(population[best])
        fits = [f[0] for f in fitnesses]
        fila = {
            "generacion": gen,
            "best_fitness": res["fitness"],
            "best_val_acc": res["best_val_acc"],
            "mean_fitness": sum(fits) / len(fits),
            "best_capas": res["capas"],
            "best_c_a": res["c_a"],
            "mean_c_a": sum(f[1] for f in fitnesses) / len(fitnesses),
            "arquitecturas_distintas": len({tuple(architecture(sentence(t), self.evaluador.hidden_multiplier)) for t in population}),
            "entrenamientos": self.evaluador.n_entrenamientos,
            "tiempo": time.time() - t0,
        }
        if self.verbose:
            print(f"Gen {gen:3d} | best fitness {fila['best_fitness']:.4f} "
                  f"(val acc {fila['best_val_acc']*100:.2f}%) | media {fila['mean_fitness']:.4f} | "
                  f"mejor red {fila['best_capas']} (C_A = {fila['best_c_a']}) | "
                  f"entrenamientos {fila['entrenamientos']} | {fila['tiempo']:.1f}s")
        return fila

    def run(self, generations=20):
        t0 = time.time()
        historial = []

        population = self.initializer.generate(self.population_size)
        fitnesses = self.evaluador.evaluate(population)
        historial.append(self.registrar(0, population, fitnesses, t0))

        for gen in range(1, generations + 1):
            hijos = self.offspring(population, fitnesses)
            fit_hijos = self.evaluador.evaluate(hijos)
            population, fitnesses = self.replacement.replace(population, fitnesses, hijos, fit_hijos)
            historial.append(self.registrar(gen, population, fitnesses, t0))

        best = min(range(len(population)), key=lambda i: fitnesses[i])
        best_tree = population[best]
        return best_tree, self.evaluador.resultado(best_tree), historial
