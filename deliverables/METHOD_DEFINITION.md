# Exact method definition

## Confirmed Site-VICReg objective

For context frames `x_c` and target frames `x_t`, the shared encoder `f` and
predictor `p` produce

\[
h_c=f(x_c),\qquad h_t=f(x_t),\qquad \hat h_t=p(h_c).
\]

The confirmed objective is

\[
L =
\lambda_{\mathrm{pred}}L_{\mathrm{pred}}
+\lambda_gL_{\mathrm{global}}
+\lambda_lL_{\mathrm{local}}
+\lambda_dL_{\mathrm{dynamic}}
+\lambda_sL_{\mathrm{site}}.
\]

For the three 5,000-update confirmation runs,

\[
(\lambda_{\mathrm{pred}},\lambda_g,\lambda_l,\lambda_d,\lambda_s)
=(2,1,1,1,1).
\]

All latent tensors have shape `(B,C,T,H,W)`. The five terms are:

1. **Prediction:**
   `L_pred = MSE(prediction, target) = MSE(p(h_c), h_t)` over the complete
   latent tensor.
2. **Global:** mean-pool `prediction` and `target` over `(T,H,W)` to `(B,C)`
   and apply two-branch corrected SIGReg with 64 random slices.
3. **Local:** flatten each of `prediction` and `target` into
   `(B*T*H*W,C)`, select the same 256 row indices from both, and apply
   corrected SIGReg.
4. **Dynamic:** form `prediction-context` and `target-context`, flatten them
   to site matrices, select the same 256 indices, and average the coordinate
   variance-floor penalties. The floor is `gamma=1`, with
   `sqrt(var + 1e-4)` and population variance (`unbiased=False`).
5. **Site-VICReg:** flatten `prediction` and `target`, select the same 256
   site indices, and apply only VICReg's variance and covariance terms:
   `40 L_std + 2 L_cov`. The Site-VICReg invariance coefficient is zero
   because `L_pred` already supplies alignment. Statistics use FP32 and one
   128-channel group.

Thus the expanded confirmed loss is

\[
L=2L_{\mathrm{pred}}+L_{\mathrm{global}}+L_{\mathrm{local}}
+L_{\mathrm{dynamic}}+(40L_{\mathrm{std,site}}+2L_{\mathrm{cov,site}}).
\]

## Sampling procedure

The local and site matrices contain all batch, latent-time, and spatial sites.
Sampling uses `min(number_of_rows, 256)` rows without replacement via a CPU
`torch.Generator` and `torch.randperm`. The seed is the configured base seed
plus a checkpointed training-step counter and a term-specific offset: 40,000
for local, 50,000 for dynamic, and 60,000 for Site-VICReg. Prediction and
target branches share the selected indices. The counter advances only during
training, so validation cadence cannot alter later training samples. The
projection sequence and sampling counter are checkpointed for reproducible
continuation.

The rows are not independent observations. Many sites come from the same
four-frame window and trajectory; neighboring convolutional sites have
overlapping receptive fields, and every site in a window shares the same
physical parameters. Site-level regularization therefore supplies many
correlated spatial-temporal observations, not 256 independent trajectories.
This is both the mechanism that stabilizes batch statistics and a limitation
on their statistical interpretation.

## Gradient paths

- `h_c` and `h_t` are produced by the same trainable encoder.
- `L_pred` sends gradients through the predictor, context encoder path, and
  target encoder path. There is no momentum encoder or target stop-gradient.
- Global, local, dynamic, and confirmed Site-VICReg terms operate on
  `prediction` and/or `target` without detaching either tensor.
- The dynamic prediction delta sends gradients through both `p(h_c)` and
  `h_c`; the target delta sends gradients through `h_t` and `h_c`.
- The confirmed `site_vicreg_scope=prediction_target` regularizes
  `prediction` and `target`. The later encoder-only pilot changes the first
  branch to `context`, but that pilot is a different method and must not be
  conflated with the confirmation.

## Relationship to the baselines

The supplied VICReg baseline treats latent sites as observations and channels
as features, combining latent invariance, coordinate variance, and covariance
decorrelation. Site-VICReg borrows its variance and covariance formulas but
removes the redundant site-level invariance term, retains JEPA tensor
prediction, and combines it with global/local SIGReg and transition variance.
VICReg should be cited as Bardes, Ponce, and LeCun, *VICReg: Variance-
Invariance-Covariance Regularization for Self-Supervised Learning*, ICLR 2022.

Corrected SIGReg uses random one-dimensional projections and an Epps--Pulley-
style characteristic-function discrepancy to match an isotropic Gaussian.
The global and local terms borrow this criterion from the assignment's SIGReg
baseline; the hierarchical choice of pooled, site, and transition views is the
project contribution. The report must cite the SIGReg source specified by the
course brief/repository and the supplied starter implementation rather than
implying that the underlying Gaussian discrepancy was invented here.

The JEPA encoder--predictor structure is inherited from the supplied physical
representation-learning starter code. The contribution is the composition and
evaluation of anti-collapse views, not the invention of JEPA, VICReg, SIGReg,
or the official downstream evaluator.

## Source-of-truth implementation

- `physics_jepa/train_jepa.py`: encoder, target, and predictor paths.
- `physics_jepa/losses/hierarchical.py`: all five loss terms and sampling.
- `physics_jepa/losses/vicreg.py`: exact variance/covariance formulas.
- `scripts/submit_site_vicreg_confirmation.sh`: confirmed coefficients,
  seeds, update budget, and sample counts.

