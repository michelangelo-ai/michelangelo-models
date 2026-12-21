# michelangelo-models

Pluggable, community-contributed model architectures for
[Michelangelo](https://github.com/michelangelo-ai/michelangelo) — installable
as a standalone Python package. The planned plugin contract connects models to
Michelangelo's training, serving, and registry infrastructure without a hard
dependency in either direction.

## Try a model

The [event transformer](src/michelangelo_models/architectures/foundation/event_transformer/)
learns a representation of a sequence of interactions and uses it for
next-item retrieval. Install the extra from a checkout to try the CPU example:

```bash
pip install '.[foundation-event-transformer]'
```

The model runs directly in PyTorch. The base install does not require PyTorch
or a running Michelangelo cluster.

To test whether click supervision helps order retrieval, run the
[OTTO transfer benchmark](evaluation/otto/) on a local sample.

## Why a separate repo

Model architectures evolve independently of the platform that trains and
serves them, and different architectures often need conflicting library
versions (PyTorch, Ray, CUDA). Splitting architectures out of core
Michelangelo into their own repo, installed via optional extras, lets each
one pin what it needs without forcing a single environment on every user of
the platform.

## Model families

"Foundation model" is one model family among others here — not the whole
scope of the repo. The repo is organized by family and architecture, e.g.:

```
architectures/
├── foundation/
│   └── <arch>/
├── embedding/
│   └── <arch>/
└── ranking/
    └── <arch>/
```

New families are welcome; each is its own top-level directory under
`architectures/`, not partitioned by contributing company. See
[Contributing](#contributing) for how ownership works.

## Planned plugin layout

```
michelangelo-models/
├── core/
│   ├── interfaces.py   # ABCs: Backbone, Tokenizer/Processor, Head, Adapter
│   ├── registry.py      # entry-point-based self-registration
│   └── model_spec.py    # ModelSpec (pydantic) — architecture metadata contract
├── architectures/
│   └── <family>/
│       └── <arch>/
│           ├── model.py
│           ├── OWNERS
│           └── pyproject.toml
├── training/     # shared training entrypoints/utilities
├── serving/      # adapters mapping a ModelSpec to core Michelangelo's serving/packaging infra
└── evaluation/   # shared eval harnesses
```

The proposed `core/` interfaces and entry-point registry are not implemented
yet. Architectures currently ship under `src/michelangelo_models/architectures/`
with optional dependencies declared in the root `pyproject.toml`.

## Installing an architecture

Each architecture is installed via its own extra:

```bash
pip install michelangelo-models[foundation-<arch>]
pip install michelangelo-models[embedding-<arch>]
```

Only that architecture's dependencies are pulled in.

## Contributing

- New architectures live under `architectures/<family>/<arch>/` with their
  own `OWNERS` file listing individual maintainers (and affiliation) — not a
  company-owned directory.
- `core/` changes require review from maintainers across at least two
  different affiliations, since changes here affect every architecture.
- New model families require an RFC first.

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the full process (coming soon).

## License

[Apache License 2.0](LICENSE)
