"""Species-independent, well-mixed steady-state population closure.
All rates in s^-1. Source is incoming atoms per second / total neutral inventory.
Does not prescribe any species-specific cross section or spatial profile.
"""
import numpy as np

def populations(excitation, decay, transitions, source):
    excitation,decay,transitions,source=map(np.asarray,(excitation,decay,transitions,source))
    mat=np.diag(decay)-transitions.T+np.outer(excitation,np.ones(len(excitation)))
    return np.linalg.solve(mat,excitation+source)
