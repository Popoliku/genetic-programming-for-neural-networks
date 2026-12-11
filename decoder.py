
from initializer import StandardInitializer
from grammar import MetaGrammar


def sentence(tree):
    if not isinstance(tree, tuple):
        return [tree]
    return [leave for child in tree[1] for leave in sentence(child)]
    

if __name__ == "__main__":
    g = MetaGrammar('S', 4, 4)
    init = StandardInitializer(g, 10, allow_duplicates=False)
    population = init.generate(30)
    for tree in population:
        print(sentence(tree))