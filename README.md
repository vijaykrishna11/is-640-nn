# A tiny neural network from scratch (IS 640)

A course exercise that builds a neural network with no libraries at all: a scalar automatic-differentiation engine, a multi-layer perceptron on top of it, and a short training loop on four toy examples. The point is to see backpropagation work one number at a time.

## Credit

`engine.py` and `nn.py` follow Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) closely, which is released under the MIT license. This repo was written while working through that material.

## What is in it

| File | What it does |
|---|---|
| `engine.py` | A `Value` class that holds one number and its gradient. It supports `+`, `*`, `**`, ReLU and the related operators, records how each value was computed, and `backward()` walks that graph in reverse to fill in every gradient. |
| `nn.py` | `Neuron`, `Layer` and `MLP` classes built from `Value`s. Hidden layers use ReLU and the last layer is linear. |
| `main.py` | Builds an `MLP(3, [4, 4, 1])`, then runs 20 steps of gradient descent on squared error for four inputs with targets 1, -1, -1 and 1, printing the loss each step. |

## Running it

Python 3 only, nothing to install:

```bash
python main.py
```

Weights start at random values, so the numbers differ from run to run.

## Known issue

The update line in `main.py` reads `p.data =+ 0.1 * p.grad`. Python reads that as `p.data = +0.1 * p.grad`, so each step replaces the weights with a multiple of their gradient instead of moving against it, and the loss does not go down reliably and can overflow. The gradient-descent step should be:

```python
p.data -= 0.1 * p.grad
```

Even with that fix, ReLU units in such a small network can stop updating, so the four-example fit can stall; a tanh activation, as in the original micrograd demo, or more steps make the toy problem easier.
