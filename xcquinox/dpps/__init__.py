"""Data projection onto parameter space (DPPS) for exchange-correlation fits.

Fritz, Fernandez-Serra, and Soler, J. Chem. Phys. 144, 224101 (2016): the
functional is parameterized by its values on an interpolation mesh, every
energy is linear in those values, and the fit is a least-squares problem with
an informative prior drawn from an ensemble of existing functionals.

- :mod:`xcquinox.dpps.basis`: the cardinal cubic-spline mesh and its coordinates;
- :mod:`xcquinox.dpps.design`: the data projected onto the mesh (design rows);
- :mod:`xcquinox.dpps.fit`: the ensemble prior, the smoothness penalty, and the
  constrained Bayesian fit;
- :mod:`xcquinox.dpps.coverage`: the data's density in parameter space (Eq. 16) and
  the projection of the data onto it (what the data determine).
- :mod:`xcquinox.dpps.model`: the DPPS functional (r2SCAN plus the mesh correction)
  through pyscfad's self-consistent field, and its design rows.
- :mod:`xcquinox.dpps.mlxc`: the MLXC group's fitted functionals (r2SCAN plus a
  change tabulated on their kernels' nodes, or as B-splines), run the same way.
"""
from xcquinox.dpps.basis import (SplineAxis, TensorBasis, alpha_coordinate,
                                 fermi_wavevector, gradient_wavevector,
                                 reduced_gradient)
from xcquinox.dpps.coverage import (DataProjection, ParameterDensity, combine,
                                    data_projection, energy_weight_exchange,
                                    parameter_density)
from xcquinox.dpps.design import design_row, first_order_target, reaction_rows
from xcquinox.dpps.fit import (EnsemblePrior, FitResult, bayesian_fit,
                                ensemble_prior, smoothness_rows)
from xcquinox.dpps.model import (DPPSFunctional, correction_rows, make_eval_xc,
                                  r2scan_energy_density, run_scf, ueg_constraint_rows)
from xcquinox.dpps.mlxc import (MLXCFunctional, SmoothCorrection, TabulatedCorrection,
                                 load_mlxc)

__all__ = [
    "SplineAxis", "TensorBasis", "alpha_coordinate", "fermi_wavevector",
    "gradient_wavevector", "reduced_gradient", "design_row", "first_order_target",
    "reaction_rows", "EnsemblePrior", "FitResult", "bayesian_fit",
    "ensemble_prior", "smoothness_rows", "DataProjection", "ParameterDensity",
    "combine", "data_projection", "energy_weight_exchange", "parameter_density",
    "DPPSFunctional", "correction_rows", "make_eval_xc", "run_scf", "ueg_constraint_rows",
    "r2scan_energy_density", "MLXCFunctional", "SmoothCorrection", "TabulatedCorrection",
    "load_mlxc",
]
