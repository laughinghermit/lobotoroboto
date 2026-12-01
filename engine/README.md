# The engine

Python, and only Python. It opens an open model of any kind by a recipe, and changes its
weights one way: fine-tuning with LoRA, to teach or to forget. It runs each test's input
through the recipe's `show` before and after every change, measures the rows held back,
keeps the weights and reverts them byte for byte. It only answers calls: it holds no rule and no record (`docs/design.md`, "The parts, and why each lives
where it does").

It runs on a laptop's processor with small models, and in a job on a rented GPU. The code
is the same in both. It computes on a GPU of NVIDIA's where there is one, and what it keeps
is the same plain numbers either way.

```
uv sync            # the environment, with PyTorch's build for a processor
uv run pytest      # the tests, on tiny models
uv run pytest -m real   # the tests that open a real model, on demand
```

## In a job on a GPU

One lockfile holds both builds of PyTorch. A job takes the one for a GPU, and installs the
engine as a package:

```
uv sync --frozen --no-default-groups --group gpu --no-editable
lobotoroboto-engine
```

Beside its store and its key, the engine is told this in a job (`__main__.py` says it in
full):

| It is told | What for |
|---|---|
| `LOBOTOROBOTO_ENGINE_HOST` | Where to listen, so that the job's own door can reach it |
| `LOBOTOROBOTO_MOUNTED` | The model that is mounted from the Hub, written `owner/name@revision=/folder`. It is checked where it is and never copied |
| `LOBOTOROBOTO_IDLE_EXIT` | After how many seconds without work it ends itself, so that nobody pays for a GPU that does nothing |
| `LOBOTOROBOTO_DEVICE` | `cpu` leaves a GPU alone |

A mounted repository holds more than the model: its card, other formats, sometimes code.
The engine opens it through a folder of links to the files the records name, so nothing
else of it can be read.
