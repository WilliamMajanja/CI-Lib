"""
ci_lib — Computational Intelligence Library
============================================

A pure-NumPy library implementing core computational intelligence algorithms
for optimization, learning, and decision-making. Designed for research,
education, and practical application in Computational Intelligence.

Modules
-------
neural        : Feedforward neural networks with backpropagation.
evolutionary  : Genetic algorithms and differential evolution.
swarm         : Particle swarm optimization and ant colony optimization.
fuzzy         : Fuzzy sets, variables, rules, and Mamdani inference.
clustering    : K-Means and DBSCAN clustering.
optimization  : Simulated annealing and gradient descent.
utils         : Preprocessing, metrics, and benchmark functions.

License
-------
MIT — see LICENSE file for details.
"""

from __future__ import annotations

__version__ = "1.0.0"

from ci_lib.clustering import DBSCAN, KMeans
from ci_lib.evolutionary import DifferentialEvolution, GeneticAlgorithm
from ci_lib.fuzzy import FuzzyInferenceSystem, FuzzyRule, FuzzySet, FuzzyVariable
from ci_lib.neural import FeedForwardNetwork
from ci_lib.optimization import GradientDescent, SimulatedAnnealing
from ci_lib.swarm import AntColonyOptimizer, ParticleSwarmOptimizer

try:
    from ci_lib.viz import PythonVisualizationEngine, VisualizationSuite
except Exception:
    VisualizationSuite = None
    PythonVisualizationEngine = None

# crypto and security are available via ci_lib.crypto / ci_lib.security

__all__ = [
    "FeedForwardNetwork",
    "GeneticAlgorithm",
    "DifferentialEvolution",
    "ParticleSwarmOptimizer",
    "AntColonyOptimizer",
    "FuzzyVariable",
    "FuzzySet",
    "FuzzyRule",
    "FuzzyInferenceSystem",
    "KMeans",
    "DBSCAN",
    "SimulatedAnnealing",
    "GradientDescent",
    "VisualizationSuite",
    "PythonVisualizationEngine",
]
