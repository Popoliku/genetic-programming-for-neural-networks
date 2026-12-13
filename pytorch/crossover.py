from abc import ABC, abstractmethod
import random

class Crossover(ABC):

    @abstractmethod
    def cross(self, parent1, parent2):
        ...

class GBX(Crossover):

    def __init__(self, grammar, max_depth):
            self.grammar = grammar
            self.max_depth = max_depth

    def cross(self, parent1, parent2):
        NT = [(c, n) for c, n in self.nt_nodes(parent1)]   # paso 1
        NT2 = self.nt_nodes(parent2)
 
        while NT:                                                                      # paso 2
            coord1, node1 = NT.pop(random.randrange(len(NT)))
            X = self.set_x(self.get_node(parent1, coord1[:-1]), coord1[-1])            # pasos 3-7
 
            while X:                                                                   # paso 8
                CS = random.choice(list(X))
                PN = [(c, n) for c, n in NT2 if n[0] == CS]
 
                while PN:                                                              # paso 9
                    coord2, node2 = PN.pop(random.randrange(len(PN)))
 
                    p1 = len(coord1) + self.depth(node2)                               # paso 10
                    p2 = len(coord2) + self.depth(node1)
                    if p1 > self.max_depth or p2 > self.max_depth:
                        continue
 
                    if node1[0] != node2[0]:                                           # pasos 12-13
                        if not self.valid_derivation(self.get_node(parent2, coord2[:-1]),
                                                     coord2[-1], node1[0]):
                            continue
 
                    child1 = self.replace(parent1, coord1, node2)                      # paso 11
                    child2 = self.replace(parent2, coord2, node1)
                    return child1, child2
 
                X.discard(CS)
 
        return parent1, parent2
    

    def nt_nodes(self, tree, coord=()):
        res = []
        for i, child in enumerate(tree[1]):
            if isinstance(child, tuple):
                res.append((coord + (i,), child))
                res.extend(self.nt_nodes(child, coord + (i,)))  
        return res
    
    def alpha(self, nodo):
        return [c[0] if isinstance(c, tuple) else c for c in nodo[1]]

    def set_x(self, parent_node, p):
         alpha = self.alpha(parent_node)
         R = self.grammar.rules[parent_node[0]]
         R = [r for r in R if len(r) == len(alpha)]
         R = [r for r in R if all(r[j] == alpha[j] for j in range(len(alpha)) if j != p)]
         return {r[p] for r in R if not self.grammar.is_terminal(r[p])}
    
    def get_node(self, tree, coord):
        for i in coord:
            tree = tree[1][i]
        return tree

    def depth(self, tree):
        if not isinstance(tree, tuple):
            return 0
        return 1 + max(self.depth(c) for c in tree[1])

    def valid_derivation(self, parent_node, p, new_symbol):
        alpha = self.alpha(parent_node)
        alpha[p] = new_symbol
        return alpha in self.grammar.rules[parent_node[0]]

    def replace(self, tree, coord, new):
        if not coord:
            return new
        symbol, children = tree
        i = coord[0]
        children = children[:i] + (self.replace(children[i], coord[1:], new),) + children[i + 1:]
        return (symbol, children)

if __name__ == "__main__":

    from grammar import MetaGrammar
    from initializer import StandardInitializer
    from decoder import sentence

    g = MetaGrammar('S', 4, 3)
    pop = StandardInitializer(g, max_depth=30, allow_duplicates=False).generate(20)
    gbx = GBX(g, max_depth=30)

    def palabra(t):
        return "".join(sentence(t))

    for _ in range(10):
        a, b = random.sample(pop, 2)
        h1, h2 = gbx.cross(a, b)
        print("padre 1:", palabra(a))
        print("padre 2:", palabra(b))
        print("hijo 1 :", palabra(h1))
        print("hijo 2 :", palabra(h2))
        print()