from abc import ABC, abstractmethod
import random

from initializer import StandardInitializer

class Mutation(ABC):

    @abstractmethod
    def mutate(self, tree):
        ...

class StandardMutation(Mutation):
    def __init__(self, grammar, max_depth, max_attempts=10):
            self.grammar = grammar
            self.max_depth = max_depth
            self.max_attempts = max_attempts
            self.initializer = StandardInitializer(grammar, max_depth)

    def mutate(self, tree):
        NT = [(c, n) for c, n in self.nt_nodes(tree) if not self.is_fixed(n[0])]
        if not NT:
            return tree

        for _ in range(self.max_attempts):
            coord, node = random.choice(NT)
            # profundidad que queda disponible por debajo de este nodo
            nuevo = self.initializer._derive(node[0], self.max_depth - len(coord))
            if nuevo is None or nuevo == node:
                continue
            return self.replace(tree, coord, nuevo)

        return tree

    def nt_nodes(self, tree, coord=()):
        res = []
        for i, child in enumerate(tree[1]):
            if isinstance(child, tuple):
                res.append((coord + (i,), child))
                res.extend(self.nt_nodes(child, coord + (i,)))
        return res

    def is_fixed(self, symbol):
        # Un símbolo es fijo si solo puede derivar una cosa (p. ej. A y Z, que son
        # siempre las capas de entrada y salida). Mutarlo no cambiaría nada.
        g = self.grammar
        if g.is_terminal(symbol):
            return True
        R = g.rules[symbol]
        return len(R) == 1 and all(g.is_terminal(s) for s in R[0])

    def replace(self, tree, coord, new):
        if not coord:
            return new
        symbol, children = tree
        i = coord[0]
        children = children[:i] + (self.replace(children[i], coord[1:], new),) + children[i + 1:]
        return (symbol, children)

if __name__ == "__main__":

    from grammar import MetaGrammar
    from decoder import sentence

    g = MetaGrammar('S', 4, 3)
    pop = StandardInitializer(g, max_depth=10, allow_duplicates=False).generate(10)
    mut = StandardMutation(g, max_depth=10)

    def palabra(t):
        return "".join(sentence(t))

    for t in pop:
        print("original:", palabra(t))
        print("mutado  :", palabra(mut.mutate(t)))
        print()
