
class Grammar:
    def __init__(self, start, rules):
        self.start = start
        self.rules = rules

    def is_terminal(self, symbol):
        return symbol not in self.rules

class MetaGrammar(Grammar):
    def __init__(self, start, input, output):
        rules = {
            'S': [['A','H','/','Z']],
            'A': [['n'] * input],
            'Z': [['n'] * output],
            'H': [['H','H'], ['/', 'N']],
            'N': [['n', 'N'], ['n']]
        }
        super().__init__(start, rules)

if __name__ == "__main__":
    print(['n'] *4)
