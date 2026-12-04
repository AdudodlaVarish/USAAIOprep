from engine import Value

a = Value(4.0)

b = a ** 0.5
c = a ** -1
d = b + c

d.backward()

print(d)
print(a)