"""Sketch: nessai with a flavour-swap group mixture for SN-neutrino fluxes
(arXiv:0802.1489). Per flavour a in {e, eb, x, xb}: Garching (A_a, mu_a, beta_a),
v_a = mu_a^2 / beta_a. The anti-nu_e flux at Earth (NH) is c12^2 F_eb + s12^2 F_xb,
so A_eb = c12^2 Etot_eb, A_xb = s12^2 Etot_xb; e and x are sampled as they are.

The eb/xb pair is sampled as a two-component mixture at Earth:
  lnN, mu_ob, V_ob    the Earth spectrum's moments (eqs. 9, 11, 13): well measured
  f, delta, rho       anti-nu_x share, mu_xb - mu_eb, v_xb - v_eb: the fig. 10 degeneracy
mu_eb = mu_ob - f delta, mu_xb = mu_ob + (1-f) delta, W = V_ob - f(1-f) delta^2,
v_eb = W - f rho, v_xb = W + (1-f) rho, N_eb = (1-f) N, N_xb = f N, A_k = N_k mu_k.
ln|d(A, mu, beta)/d(new)| = 2 lnN + sum_k (2 ln beta_k - ln mu_k): add it to the
physical log prior. The flavour swap (a)<->(b) is (f, delta, rho) -> (1-f, -delta, -rho).
"""
import numpy as np
from nessai.flowmodel.group_mixture import GroupFlowProposalMixin, make_group_mixture_flow
from nessai.flowsampler import FlowSampler
from nessai.model import Model
from nessai.proposal import FlowProposal

NAMES = ["lnN", "mu_ob", "V_ob", "f", "delta", "rho",  # eb/xb mixture
         "lnA_e", "mu_e", "beta_e", "lnA_x", "mu_x", "beta_x"]


def to_physical(x):
    """The reparametrisation: mixture coordinates -> Garching (A, mu, beta)."""
    N, f, d = np.exp(x["lnN"]), x["f"], x["delta"]
    mu_eb, mu_xb = x["mu_ob"] - f * d, x["mu_ob"] + (1 - f) * d
    W = x["V_ob"] - f * (1 - f) * d**2
    v_eb, v_xb = W - f * x["rho"], W + (1 - f) * x["rho"]  # must be > 0
    return dict(
        A_eb=(1 - f) * N * mu_eb, mu_eb=mu_eb, beta_eb=mu_eb**2 / v_eb,
        A_xb=f * N * mu_xb, mu_xb=mu_xb, beta_xb=mu_xb**2 / v_xb,
        A_e=np.exp(x["lnA_e"]), mu_e=x["mu_e"], beta_e=x["beta_e"],
        A_x=np.exp(x["lnA_x"]), mu_x=x["mu_x"], beta_x=x["beta_x"],
    )


def swap(p, modes, inverse=False):  # Z2, its own inverse; physical coordinates
    s = modes.to(p["f"].dtype)
    return {**p, "f": p["f"] + s * (1 - 2 * p["f"]),
            "delta": p["delta"] * (1 - 2 * s), "rho": p["rho"] * (1 - 2 * s)}


SwapFlow = make_group_mixture_flow(
    group_action_fn=swap, group_size=2, param_names=NAMES,
    in_fundamental_domain=lambda p: p["delta"] >= 0,  # tau = <E_xb>/<E_eb> >= 1
)


class SwapProposal(GroupFlowProposalMixin, FlowProposal):
    _FlowModelClass = SwapFlow


class SNModel(Model):
    names = NAMES
    bounds = {...}  # symmetric under the swap: f in [0, 1], delta and rho in [-d, d]
    # fold instead: delta in [0, d] and the default FlowProposal (exact for IBD only)

    def log_prior(self, x):
        p = to_physical(x)
        ...  # physical prior at p + the Jacobian above; -inf outside its support

    def log_likelihood(self, x):
        return ...  # the existing likelihood, evaluated at to_physical(x)


fs = FlowSampler(
    SNModel(), output="outdir/sn", nlive=2000,
    flow_proposal_class=SwapProposal,
    reparameterisations={n: "z-score" for n in NAMES},
)
fs.run()
