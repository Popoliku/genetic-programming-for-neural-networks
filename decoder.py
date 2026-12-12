
from initializer import StandardInitializer
from grammar import MetaGrammar
from tensorflow import keras


def sentence(tree):
    if not isinstance(tree, tuple):
        return [tree]
    return [leave for child in tree[1] for leave in sentence(child)]

def architecture(tokens):
    layer_sizes = []
    count = 0
    for tok in tokens:
        if tok == '/':
            layer_sizes.append(count)
            count = 0
        else:
            count += 1
    layer_sizes.append(count)
    '''
    for i in range(len(layer_sizes)):
        if i == 0 or i == len(layer_sizes) - 1:
            continue
        else:
            layer_sizes[i] = layer_sizes[i] * 4
    '''
    return layer_sizes

def build_model(layer_sizes):
    n_in = layer_sizes[0]
    hidden_sizes = layer_sizes[1:-1]
    n_out = layer_sizes[-1]

    model = keras.Sequential()
    model.add(keras.layers.InputLayer(shape=(n_in,), batch_size=None))
    for size in hidden_sizes:
        model.add(keras.layers.Dense(size, activation='relu', kernel_initializer='he_normal'))
        model.add(keras.layers.BatchNormalization())
    model.add(keras.layers.Dense(n_out, activation='softmax'))
    return model

def decode(tree):
    tokens = sentence(tree)
    layer_sizes = architecture(tokens)
    model = build_model(layer_sizes)
    return model


if __name__ == "__main__":
    g = MetaGrammar('S', 4, 4)
    init = StandardInitializer(g, 10, allow_duplicates=False)
    population = init.generate(30)
    for tree in population:
        print(sentence(tree))