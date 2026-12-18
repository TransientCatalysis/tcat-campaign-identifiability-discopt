"""CO oxidation on Pt: mechanism, reactors and discopt Experiments.

The mechanism is declared with discopt-mkm. The packed-bed reactor (molar-flow PFR with a
pseudo-steady surface) and the differential (Harrick) cell are discopt-mkm's ``compile_jax``
simulations, differentiable in the barriers. The Experiments hand them to discopt's
``estimate_parameters`` and discopt-doe's ``compute_fim`` / ``profile_likelihood``.

Generating conventions (the authors' tcat_ident/coox.py): Ea = (0, 0.981, 0.750) eV,
ln A = ln(kB T / h), k_r = k_f exp(dE / kB T) with dE = (-0.223, -1.288, -1.576) eV,
rho_a = 1e18 sites/g, F_total = 1e-4 mol/s, equimolar CO/O2 at 1 bar.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

import discopt.mkm as mk
from discopt.estimate import Experiment, ExperimentModel

jax.config.update("jax_enable_x64", True)

KB = 8.617333262e-5
H_EV_S = 4.135667696e-15
N_A = 6.022e23
RHOA_MOL = 1e18 / N_A
F_TOTAL = 1e-4
EA_TRUE = (0.0, 0.981, 0.75)
DE = (-0.223, -1.288, -1.576)
GASES = ("CO", "O2", "CO2")
W_E1 = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 70.0, 100.0]
W_E2 = [1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 70.0, 100.0]
W_E4 = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
BANDS = jnp.asarray([1.0, 0.8])          # IR band amplitudes for CO*, O*
PARAMS = ["Ea_0", "Ea_1", "Ea_2"]
GUESS = {"CO*": 0.98, "O*": 1e-6}        # the CO-poisoned branch the authors' relaxation finds
SUBSTEPS = 128                    # 32 gives NaN past a steep conversion front at some fit trial points


def eyring(T):
    return KB * T / H_EV_S


def build_mkm(T):
    """The three-step mechanism. Species enthalpies make K_eq = exp(-dE/kBT) (S = 0)."""
    m = mk.Model("co_ox_pt", T=T, R=KB)
    s = m.site("*", density=1.0)
    CO, O2 = m.gas("CO", H=0.0), m.gas("O2", H=0.0)
    H_COs, H_Os = DE[0], DE[1] / 2
    CO2 = m.gas("CO2", H=DE[2] + H_COs + H_Os)
    COs = m.adsorbate("CO*", site=s, H=H_COs)
    Os = m.adsorbate("O*", site=s, H=H_Os)
    A = eyring(T)
    m.step(CO + s >> COs, A=A, Ea=EA_TRUE[0])
    m.step(O2 + 2 * s >> 2 * Os, A=A, Ea=EA_TRUE[1])
    m.step(COs + Os >> CO2 + 2 * s, A=A, Ea=EA_TRUE[2])
    return m


def make_pfr(T, W):
    """f(Ea(3)) -> (outlet y (n, 3) [CO, O2, CO2], coverages (n, 2) [CO*, O*])."""
    feed = {"CO": 0.5 * F_TOTAL, "O2": 0.5 * F_TOTAL, "CO2": 0.0}
    sim = mk.compile_jax(build_mkm(T), mk.JaxPFR(feed=feed, basis="molar_flow", pressure=1.0, cat_density=RHOA_MOL),
                         parameters=PARAMS, substeps=SUBSTEPS, guess=GUESS)
    W = [float(w) for w in W]

    def run(Ea):
        out = sim(jnp.asarray(Ea, float), W=W)
        return out["mole_fraction"], out["coverage"]
    return run


def make_harrick(T, y_co):
    """f(Ea(3)) -> coverages (n, 2) at gas (y_CO, 1 - y_CO, 0), 1 bar."""
    sim = mk.compile_jax(build_mkm(T), mk.DifferentialReactor(pressures={"CO": 0.5, "O2": 0.5, "CO2": 0.0}),
                         parameters=PARAMS, guess=GUESS)
    y = jnp.asarray(y_co, float)
    P = jnp.stack([y, 1.0 - y, jnp.zeros_like(y)], axis=1)
    return lambda Ea: jax.vmap(lambda p: sim(jnp.asarray(Ea, float), pressures=p)["coverage"])(P)


def gas_sigma(y):
    """The paper's gas noise: sigma = max(0.01 |y|, 1e-4) in mole fraction."""
    return np.maximum(0.01 * np.abs(y), 1e-4)


def fwd_ad(f):
    """f(x) with a JVP written as an explicit J @ t (forward-mode Jacobian), so reverse
    mode, which discopt's kernels use, transposes a matrix product."""
    f = jax.jit(f)
    jac = jax.jit(jax.jacfwd(f))

    @jax.custom_jvp
    def g(x):
        return f(x)

    @g.defjvp
    def _(p, t):
        return f(p[0]), jac(p[0]) @ t[0]
    return g


@dataclass
class PFRExperiment(Experiment):
    """Outlet [CO, O2, CO2] at several loadings, one temperature; unknowns the barriers in
    ``fit`` (others at truth); sigma at the noise-free truth, as the paper's FIM uses."""
    T: float
    W: list
    fit: tuple = ("Ea2", "Ea3")
    bounds: float = 0.6

    def __post_init__(self):
        run = make_pfr(self.T, self.W)
        self.idx = [int(n[-1]) - 1 for n in self.fit]
        base = jnp.asarray(EA_TRUE)
        self.fn = fwd_ad(lambda x: run(base.at[jnp.asarray(self.idx)].set(x))[0].reshape(-1))
        self.names = [f"T{self.T:.0f}_W{w:g}_{g}" for w in self.W for g in GASES]
        y0 = np.asarray(run(base)[0]).ravel()
        self.sigma = dict(zip(self.names, gas_sigma(y0)))

    def create_model(self, **kwargs):
        import discopt.modeling as dm
        m = dm.Model(f"pfr_{self.T:.0f}")
        params = {n: m.continuous(n, lb=EA_TRUE[j] - self.bounds, ub=EA_TRUE[j] + self.bounds)
                  for n, j in zip(self.fit, self.idx)}
        node = dm.custom(lambda *e: self.fn(jnp.stack([jnp.asarray(v, float) for v in e])),
                         name=f"pfr{self.T:.0f}")(*params.values())
        return ExperimentModel(model=m, unknown_parameters=params, design_inputs={},
                               responses={n: node[i] for i, n in enumerate(self.names)},
                               measurement_error=dict(self.sigma))


@dataclass
class CampaignExperiment(Experiment):
    """Several readouts sharing the fitted parameters, as one discopt Experiment.

    blocks: (kind, label, T, X) with kind "gas" (PFR outlet at loadings X), "bands" (Harrick IR
    bands 1.0 thCO* + 0.8 thO* along CO ladder X) or "thCO" (Harrick thCO* only).
    fit: names among Ea1..3 and lnA1..3. A fitted lnA_i is a T-independent prefactor and enters
    each block as the effective barrier Ea_i - kB T (lnA_i - ln(kB T/h)).
    priors: {name: (mu, sd)} added as pseudo-observations "prior_<name>" (MAP).
    """
    blocks: tuple
    fit: tuple = ("Ea2", "Ea3")
    nominal: dict = field(default_factory=lambda: {"Ea1": EA_TRUE[0], "Ea2": EA_TRUE[1], "Ea3": EA_TRUE[2]})
    bounds: dict = field(default_factory=lambda: {"Ea2": (0.85, 1.12), "Ea3": (0.55, 0.95)})
    priors: dict = field(default_factory=dict)
    sigma: dict | None = None

    def _ea_eff(self, x, T):
        th = dict(self.nominal)
        th.update({n: x[k] for k, n in enumerate(self.fit)})
        ln_ey = float(np.log(eyring(T)))
        Ea = []
        for i in (1, 2, 3):
            e = th.get(f"Ea{i}", EA_TRUE[i - 1])
            if f"lnA{i}" in th:
                e = e - KB * T * (th[f"lnA{i}"] - ln_ey)
            Ea.append(e)
        return jnp.stack([jnp.asarray(e, float) for e in Ea])

    def __post_init__(self):
        self.fns, self.names, sig = [], [], {}
        for kind, lab, T, X in self.blocks:
            if kind == "gas":
                run = make_pfr(T, X)
                raw, cols = (lambda Ea, run=run: run(Ea)[0].reshape(-1)), GASES
            elif kind == "bands":
                h = make_harrick(T, X)
                raw, cols = (lambda Ea, h=h: (h(Ea) * BANDS).reshape(-1)), ("bandCO", "bandO")
            else:
                h = make_harrick(T, X)
                raw, cols = (lambda Ea, h=h: h(Ea)[:, 0]), ("thCO",)
            fn = fwd_ad(lambda x, raw=raw, T=T: raw(self._ea_eff(x, T)))
            names = [f"{lab}_{i}_{c}" for i in range(len(X)) for c in cols]
            y0 = np.asarray(fn(jnp.asarray([float(self.nominal[n]) for n in self.fit])))
            sig.update(zip(names, gas_sigma(y0) if kind == "gas" else np.full(y0.shape, 0.01)))
            self.fns.append(fn)
            self.names.append(names)
        sig.update({f"prior_{n}": sd for n, (mu, sd) in self.priors.items()})
        self.sigma = sig if self.sigma is None else {**sig, **self.sigma}

    def prior_data(self):
        return {f"prior_{n}": float(mu) for n, (mu, sd) in self.priors.items()}

    def predict(self, x):
        x = jnp.asarray(x, float)
        return {n: float(v) for fn, names in zip(self.fns, self.names) for n, v in zip(names, fn(x))}

    def create_model(self, **kwargs):
        import discopt.modeling as dm
        m = dm.Model("coox_campaign")
        params = {n: m.continuous(n, lb=self.bounds[n][0], ub=self.bounds[n][1]) for n in self.fit}
        responses = {}
        for k, (fn, names) in enumerate(zip(self.fns, self.names)):
            node = dm.custom(lambda *e, fn=fn: fn(jnp.stack([jnp.asarray(v, float) for v in e])),
                             name=f"blk{k}")(*params.values())
            responses.update({n: node[i] for i, n in enumerate(names)})
        for n in self.priors:
            responses[f"prior_{n}"] = params[n]
        return ExperimentModel(model=m, unknown_parameters=params, design_inputs={},
                               responses=responses, measurement_error=dict(self.sigma))
