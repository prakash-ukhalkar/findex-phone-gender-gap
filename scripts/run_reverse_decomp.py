"""Robustness: gender-gap decomposition with women's coefficients as the reference."""
from src import load, decomposition
ind = load.run(save=False)
decomposition.run(ind, "account", reference="women")
print("REVERSE DONE")
