# Models Built with CI-Lib

This document showcases models and analyses created using CI-Lib, demonstrating the combined power of Python (NumPy, SciPy, statsmodels, scikit-learn-free algorithms) and R (ggplot2, tidyverse, survival, forecast).

## 1. Neural Network for Function Approximation
- **Module**: `ci_lib.neural.FeedForwardNetwork`
- **Task**: Approximate non-linear functions (sin, polynomial)
- **Python**: NumPy backprop, matplotlib visualization
- **R**: ggplot2 residual plots, forecast accuracy

## 2. Genetic Algorithm for Optimization
- **Module**: `ci_lib.evolutionary.GeneticAlgorithm`
- **Task**: Minimize Rosenbrock / Rastrigin
- **Python**: convergence curves with matplotlib/seaborn
- **R**: tidyverse summary statistics, ggplot2 boxplots

## 3. Fuzzy Inference for Decision Support
- **Module**: `ci_lib.fuzzy.FuzzyInferenceSystem`
- **Task**: Risk assessment, control systems
- **Python**: Mamdani inference, matplotlib surfaces
- **R**: ggplot2 contour plots

## 4. Clustering for Pattern Discovery
- **Module**: `ci_lib.clustering.KMeans`, `DBSCAN`
- **Task**: Customer segmentation, anomaly detection
- **Python**: scatter plots, silhouette analysis
- **R**: factoextra, ggplot2

## 5. Post-Quantum Crypto Models
- **Module**: `ci_lib.crypto`
- **Task**: Kyber KEM, Dilithium signatures, Shor/Grover demos
- **Python**: NumPy lattice ops, matplotlib of Shor's period finding
- **R**: ggplot2 key-size comparisons, survival analysis of attack cost

## 6. Swarm Intelligence
- **Module**: `ci_lib.swarm.ParticleSwarmOptimizer`, `AntColonyOptimizer`
- **Task**: TSP, continuous optimization
- **Python**: animated convergence
- **R**: gganimate (via r_bridge)

## Python + R Power
CI-Lib's `r_bridge` lets you pass DataFrames between Python and R, run ggplot2, and combine the best of both ecosystems. See `ci_lib/viz/r_bridge.py`.

## Reproducing
```bash
pip install -e ".[all]"
python experiments/run_all.py
```
EOF