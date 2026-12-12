"""Component-wise composition conversions in a fixed component order."""
import numpy as np


def mole_to_mass(mole_fraction, molar_mass):
    mass = np.asarray(mole_fraction) * np.asarray(molar_mass)
    return mass / mass.sum(axis=-1, keepdims=True)


def mass_to_mole(mass_fraction, molar_mass):
    amount = np.asarray(mass_fraction) / np.asarray(molar_mass)
    return amount / amount.sum(axis=-1, keepdims=True)
