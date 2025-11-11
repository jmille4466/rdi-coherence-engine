# RDI Coherence Engine™

Non-Markovian memory for sequential decision systems.

## Proven Results
- **43.3% vs 0%** - Non-Markovian trap navigation 
- **10/10 vs 0/10** - Oscillating field escape
- **Alpha < 1.5** - Guaranteed variance bounds
- **40% revival detection** - Identifies non-Markovian patterns

## Quick Start

Install:
```bash
pip install -e .
```

Run benchmark (achieves 43.3% success vs 0% baseline):
```bash
python benchmark.py
```

Simple demo:
```bash
python examples/demo.py
```

## This Repository Contains
- **Full working implementation** that achieved published results
- **Functional variance discrimination** (not decorative)
- **Complete metrics export** (alpha, path_var, revival, confidence)
- **Real-world test scenarios** (autonomous driving, trap navigation)


## License
- Open Core (MIT): See LICENSE-MIT
- Commercial Features: See LICENSE-COMMERCIAL.md

## Contact
Joe R. Miller - joemiller137@gmail.com