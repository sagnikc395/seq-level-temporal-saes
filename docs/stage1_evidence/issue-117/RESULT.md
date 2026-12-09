# Issue 117 verification

Sourced root `env.sh` with a temporary local `STSAE_ROOT` and the existing
Python environment. The local smoke check stubbed the Unity `module` command.

```text
{'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
rehearsal.py reached dataset loading after its BLAS assertion
FileNotFoundError: missing.hashes (no output directory created)
```

The rehearsal check stopped at dataset loading, before fitting. For the
negative check, `build_dataset` received one valid blacklist and one missing
file. It raised on the missing file before loading the tokenizer or creating
the output directory. The regression test also checks the hash union from a
readable blacklist.
