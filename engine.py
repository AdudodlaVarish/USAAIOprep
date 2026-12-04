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
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def backward_add():
            self.grad += out.grad
            other.grad += out.grad 

        out._backward = backward_add
        return out

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def backward_mul():
            self.grad += out.grad * other.data
            other.grad += out.grad * self.data            

        out._backward = backward_mul
        return out

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * ((other) ** -1)

    def __rtruediv__(self, other):
        if self.data == 0:
            raise ZeroDivisionError
        return other * self ** -1

    def __pow__(self, value):
        out = Value(self.data ** value, (self,), "**")

        def backward():
            self.grad += out.grad * value * self.data ** (value - 1)

        out._backward = backward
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

            


            


        

