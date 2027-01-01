"""Driving-weighted object gains. Ground truth is offline only."""
import numpy as np

def marginal(values, old, new, relevance):
    return float(relevance * (values[new] - values[old]))

def reference(group):
    """Same context as the frozen forest labels. Never pass this to the actor."""
    from .joint_screen import score
    tables = []
    for s in group:
        boxes = dict.fromkeys(s['o'], 1)
        table = {}
        for k, o in s['o'].items():
            vals = [score(s, boxes | {k: level}) for level in range(3)]
            table[k] = tuple(marginal(vals, 0, j, o['rel']) for j in range(3))
        tables.append(table)
    return tables

def utility(tables, done):
    """Mean over vehicles. Only the latest complete representation counts."""
    return float(np.mean([sum(tab[k][level] for k, level in ch.items())
                          for tab, ch in zip(tables, done, strict=True)]))
