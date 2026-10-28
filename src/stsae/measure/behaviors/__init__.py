"""Behavior dataset builders.  One module per behavior, all emitting the frozen
``data/behaviors/<behavior>.jsonl`` record schema (``stsae.data.behaviors``).

  entities.py         multi-token entities being written          (#7)
  structural.py       open quote / bracket / announced list       (#8)
  langswitch.py       the point where the text switches language  (#9)
  rhyme.py            rhyme planning, where measurable            (#10)
  axbench_control.py  AxBench concepts -- the expected-null arm   (#10)
"""
