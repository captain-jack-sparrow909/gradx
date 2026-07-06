### GradX:

is basically auto-grad engine

### AutoGrad:

automatic gradient, it implements back propagation

### Back propagation:

algorithm that allows you to efficiently evaluate the gradient of some kind of loss function with respect to the weights of a NN, that allows us to iteratively tune the weights of that NN to minimize the loss function and therefore improve the accuracy the Network.

Back propagation would be at the mathematical core of any modern deep NN library i-e: pytorch or jaxx.

### what is GradX for ?

it allows you to build out mathematical expressions

```python
from gradx.engine import Value

a = Value(-4.0)
b = Value(2.0)
c = a + b
d = a * b + b**3
c += c + 1
c += 1 + c + (-a)
d += d * 2 + (b + a).relu()
d += 3 + (b - a).relu()
e = c - d
f = e**2
g = f/2.0
g += 10.0/f

print(f"{g.data:.4f}")  #prints 24.7041
g.backward()
print(f"{a.grad:.4f}")  #prints 138.8338; it's equivalent to dg/da
print(f"{b.grad:.4f}")   #prints 645.5773; equivalent to dg/db
```

### Neural Networks:

are just mathematical expressions, it take input data as input and it take the weights of NN as input, the outputs are predictions of your NN or loss function.


### what is derivate:
if you add a small h to a function f(a) i-e: f(a + h) and then subtract f(a) from it and then divide it by h, where does the slop tend to go
    L = f(a + h) - f(a)/h
