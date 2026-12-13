
from abc import ABC, abstractmethod

class Replacement(ABC):

    @abstractmethod
    def replace(self, population, fitnesses, offspring, offspring_fitnesses):
        ...

class ElitistReplacement(Replacement):
    def __init__(self, n_elite=2):
        self.n_elite = n_elite

    def replace(self, population, fitnesses, offspring, offspring_fitnesses):
        n = len(population)

        orden = sorted(range(n), key=lambda i: fitnesses[i])
        elite = orden[:self.n_elite]
        nueva_pop = [population[i] for i in elite]
        nuevos_fit = [fitnesses[i] for i in elite]

        orden_hijos = sorted(range(len(offspring)), key=lambda i: offspring_fitnesses[i])
        for i in orden_hijos[:n - self.n_elite]:
            nueva_pop.append(offspring[i])
            nuevos_fit.append(offspring_fitnesses[i])

        return nueva_pop, nuevos_fit

class SteadyStateReplacement(Replacement):
    def replace(self, population, fitnesses, offspring, offspring_fitnesses):
        nueva_pop = list(population)
        nuevos_fit = list(fitnesses)

        for hijo, fit in zip(offspring, offspring_fitnesses):
            peor = max(range(len(nueva_pop)), key=lambda i: nuevos_fit[i])
            if fit < nuevos_fit[peor]:
                nueva_pop[peor] = hijo
                nuevos_fit[peor] = fit

        return nueva_pop, nuevos_fit
