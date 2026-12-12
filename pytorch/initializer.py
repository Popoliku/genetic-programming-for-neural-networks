
from abc import ABC, abstractmethod
import random

class Initializer(ABC):
    def __init__(self, grammar, allow_duplicates=True):
        self.grammar = grammar
        self.allow_duplicates = allow_duplicates

    @abstractmethod
    def derive(self):
        ...

    def generate(self, population_size):
        seen = set()
        population = []
        while len(population) < population_size:
            tree = self.derive()
            if tree is None:
                continue
            if not self.allow_duplicates and tree in seen:
                continue
            seen.add(tree)
            population.append(tree)
        return population

class StandardInitializer(Initializer):
    def __init__(self, grammar, max_depth, allow_duplicates=True):
        super().__init__(grammar, allow_duplicates)
        self.max_depth = max_depth

    def derive(self):
        return self._derive(self.grammar.start, self.max_depth)

    def _derive(self, symbol, max_depth):
        g = self.grammar
        if g.is_terminal(symbol):
            return symbol
        if max_depth <= 0:
            return None
        production = random.choice(g.rules[symbol])
        children = []
        for p in production:
            child = self._derive(p, max_depth - 1)
            if child is None:
                return None
            children.append(child)
        return (symbol, tuple(children))





    
