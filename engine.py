class Value:
    def __init__(self, data, parents = (), op = ""):
        self.data = data
        self.grad = 0.0

        self._prev = set(parents)
        self._op = op
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"

    def __add__(self, other):
        out = Value(self.data + other.data, (self, other), "+")

        def backward_add():
            self.grad += out.grad
            other.grad += out.grad 

        out._backward = backward_add
        return out

    def __mul__(self, other):
        out = Value(self.data * other.data, (self, other), "*")

        def backward_mul():
            self.grad += out.grad * other.data
            other.grad += out.grad * self.data

        out._backward = backward_mul
        return out

    def __pow__(self, value):
        out = Value(self.data ** value, (self,), "**")

        def backward_pow():
            self.grad += value * self.data ** (value - 1) * self.grad

        out._backward = backward_pow
        return out

    def __neg__(self):
        return self * Value(-1)

    def backward(self):

        visited = set()
        topo = []

        def visit(node):

            if node in visited:
                return 
            visited.add(node)

            for parent_node in node._prev:
                visit(parent_node)

            topo.append(node)

        visit(self)
        self.grad = 1.0

        for node in reversed(topo):
            node._backward()

            


            


        

