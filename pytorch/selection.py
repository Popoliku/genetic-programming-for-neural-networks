
from abc import ABC, abstractmethod
import numpy as np
import random

class Selector(ABC):

    @abstractmethod
    def select(self, population, fitnesses, k):
        ...

class TournamentSelection(Selector):

    def __init__(self, tournament_size=3):
        self.tournament_size = tournament_size

    def select(self, population, fitnesses, k):
        n = len(population)
        selected = []
        for _ in range(k):
            candidatos = random.sample(range(n), self.tournament_size)
            ganador = min(candidatos, key=lambda i: fitnesses[i])
            selected.append(population[ganador])
        return selected