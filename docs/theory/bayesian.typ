#import "/.calepin/calepin.typ" as calepin
#import "/_lib/ui.typ": *
#show: math-html

#set document(title: [Bayesian regularization])
#metadata((description: "Hierarchical Bayesian model, optimal Bayesian regularization, relevance vector regression and full Bayesian inference.")) <website-metadata>

#set math.equation(numbering: n => numbering("(1)", n), supplement: "Eq.")

#title()

The Bayesian framework gives a probabilistic reading of regularization: the regularization term is the negative logarithm of a *prior* distribution on the sources, and the regularized solution is the *maximum a posteriori* (MAP) estimate. Going one step further, the hyperparameters (noise level, prior precision, prior shape) can be treated as random variables and estimated from the data @Aucejo2016 @Aucejo2018c @Aucejo2019a.

= Hierarchical model

The formulation `Bayesian(prior; τn, τs, q)` is built on the following hierarchical model.

/ Likelihood: the noise is Gaussian with covariance $bold(R) slash tau_n$, where $bold(R)$ is the (whitening) covariance given to `solve`. The meaning of $tau_n$ depends on whether $bold(R)$ is provided:
  - without $bold(R)$, the covariance is $bold(I) slash tau_n$ and $tau_n$ is the *noise precision*, i.e. the inverse of the noise variance, estimated by default;
  - with $bold(R)$, $tau_n$ is a dimensionless *scale factor* of the noise covariance: $tau_n = 1$ (default) when $bold(R)$ is the exact covariance, or estimated when $bold(R)$ only gives the relative variances of the data.

/ Prior: for each group $g$, the components of $bold(v)_g = bold(L)_g bold(u)_g$ follow a *generalized Gaussian* distribution of shape $q_g$ and precision $tau_(s,g)$. The shape $q_g = 2$ gives a Gaussian prior, $q_g = 1$ a Laplace prior.

/ Hyperpriors: weakly informative Gamma distributions on the precisions and the shapes (see #link(<hyperpriors>)[below]).

In its more general form, the joint posterior reads:

$ p(bold(u), tau_n, bold(tau_s), bold(q) | y) prop p(y | bold(u), tau_n) space.hair p(tau_n) product_(g = 1)^G p(bold(u)_g | tau_(s,g), q_g) space.hair p(tau_(s,g)) space.hair p(q_g), $
where $bold(tau_s) = [tau_(s,1), dots, tau_(s,G)]$ and $bold(q) = [q_1, dots, q_G]$.

Real and complex (circular) data lead to different distributions:

#table(
  columns: (auto, 1fr, 1fr),
  align: left,
  table.header([], [*Real data*], [*Complex data (circular)*]),
  [Likelihood], [$(tau_n slash 2 pi)^(N slash 2) exp(-tau_n norm(bold(r))^2 slash 2)$], [$(tau_n slash pi)^N exp(-tau_n norm(bold(r))^2)$],
  [Prior (per component)], [$prop exp(-(tau_s slash q) |bold(v)|^q)$], [$prop exp(-tau_s |bold(v)|^q)$],
  [MAP in $bold(u)$], [$1/2 norm(bold(y) - bold(H u))_R^2 + sum_g lambda_g / q_g norm(bold(L)_g bold(u)_g)_(q_g)^(q_g)$], [$norm(bold(y) - bold(H u))_R^2 + sum_g lambda_g norm(bold(L)_g bold(u)_g)_(q_g)^(q_g)$],
)

with $bold(r) = bold(y) - bold(H u)$ and $lambda_g = tau_(s,g) slash tau_n$. For a fixed set of hyperparameters, the MAP estimate is thus an #link("regularization.html")[additive regularization] whose parameters are the ratios of the prior and noise precisions.

== Complex data: circular prior

For complex data, each component $v_i$ of $bold(v)_g$ is a complex number, i.e. a random variable on the plane $bb(C) tilde.eq bb(R)^2$, and a generalized Gaussian distribution on $bb(C)$ is not uniquely defined. `SourceEstimation.jl` uses the *circular* generalized Gaussian distribution, whose density depends only on the modulus of $v$ (it is invariant under the rotations $v -> e^(i theta) v$):

$ p(v_i | tau_s, q) = (q space.hair tau_s^(2 slash q)) / (2 pi space.hair Gamma(2 slash q)) exp(-tau_s abs(v_i)^q). $

The independence of the components only makes the multivariate distribution the product of these densities; the circularity assumption is what yields a penalty on the modulus, $norm(bold(v)_g)_(q_g)^(q_g)$, the one handled by the #link("algorithms.html")[IR weights]. Two consequences:

- the normalization is computed over the plane, i.e. two real dimensions: each component contributes a factor $tau_s^(2 slash q)$, against $tau_s^(1 slash q)$ for real data. This is the origin of the terms $2 M_g slash q_g$ and $Gamma(2 slash q_g)$ in the #link(<hyperparameter-updates>)[updates of the hyperparameters];
- for $q != 2$, the real and imaginary parts of $v$ are *not* independent. The Gaussian case $q = 2$, the circular complex normal distribution of precision $tau_s$, is the only one where they are. By symmetry, they are nevertheless always uncorrelated: they are dependent, but $bb(E)[op("Re")(v) op("Im")(v)] = 0$.

#calepin.elements.callout(kind: "note")[
In Ref.~@Aucejo2019a, the sources are assumed to be real random vectors for practical reasons: the prior is the real generalized Gaussian distribution, of normalization $tau_(s,g)^(M_g slash q_g)$, applied to the complex sources. Read as a density of $v$ on $bb(C)$, it is not normalized, since $integral_(bb(C)) (q tau^(1 slash q)) / (2 Gamma(1 slash q)) e^(-tau abs(v_i)^q) dif A = (pi Gamma(2 slash q)) / (Gamma(1 slash q) tau^(1 slash q))$ depends on $tau$ and $q$. It is nevertheless the exact model in which the modulus $rho = abs(v)$ follows the half generalized Gaussian distribution $p(rho) = (q tau^(1 slash q)) / Gamma(1 slash q) e^(-tau rho^q)$, i.e. the law of $abs(x)$ for a real generalized Gaussian $x$, and the phase is uniform on $[0, 2 pi)$, the MAP being computed in polar coordinates $(rho, theta)$.

Both models belong to the family of circular priors whose modulus follows a generalized gamma distribution $p(rho) prop rho^(d-1) e^(-tau rho^q)$: $d = 1$ for the paper, $d = 2$ for the circular generalized Gaussian distribution used here (`prior_dimension`), whose MAP is taken in Cartesian coordinates, i.e. with respect to the same measure as the likelihood. For $q_g = 2$, the circular prior is a complex normal distribution, like the noise, so that $lambda_g = sigma_n^2 slash sigma_v^2$ with $sigma_v^2 = bb(E)|v|^2$ and $sigma_n^2$ the noise variance, whereas the paper's model gives half this value.
]

== Hyperpriors <hyperpriors>

The MAP and the Gibbs sampler use the same hyperpriors, except for the rate of the shapes. With $cal(G)(a, b)$ the Gamma distribution of density $prop x^(a - 1) e^(-b x)$:

#table(
  columns: (auto, auto, 1fr, 1fr),
  align: left,
  table.header([*Parameter*], [*Hyperprior*], [*`MAP()`*], [*`Gibbs()`*]),
  [Precisions $tau_(s,g)$, $tau_n$], [$cal(G)(a, b)$], [$a -> 0$, $b = 10^(-10)$], [$a -> 0$, $b = 10^(-10)$],
  [Shapes $q_g$, on `shape_bounds`], [$cal(G)(a_q, b_q)$], [$a_q = 1$, $b_q = 10^(-4)$], [$a_q = 1$, $b_q = 1$],
  [Precisions $tau_(s i)$ of `ARD`], [$cal(G)(a_i, b)$], [$a_i = 1$, $b = 10^(-10)$], [$a_i = 1$, $b = 10^(-10)$],
)

The rate $b$ is given in #link(<normalized-units>)[normalized units]. The hyperpriors of $tau_(s,g)$ and $tau_n$ are thus $p(tau) prop 1 slash tau$ (Jeffreys), that of $q_g$ is $p(q_g) prop e^(-b_q q_g)$, and that of $tau_(s i)$ is flat.

#calepin.elements.callout(kind: "note")[
*Why these choices?*

- *$bold(1 slash tau)$ rather than a flat hyperprior.* Expressing $bold(u)$ in another unit multiplies $tau_(s,g)$ by a factor $s^(q_g)$. With a flat hyperprior, this factor remains in the prior of $q_g$, so that the shapes drawn by the sampler depend on the unit. With $1 slash tau_(s,g)$, they do not. The exponent of $tau_n$ does not depend on the shapes: the same hyperprior is used for consistency.
- *Same MAP as in Ref.~@Aucejo2019a.* The mode of a distribution depends on the variable in which its density is written. The mode of $cal(G)(alpha, beta)$ is $(alpha - 1) slash beta$ with respect to $tau$, but $alpha slash beta$ with respect to $log tau$. The flat hyperprior ($a = 1$) with the mode in $tau$ and the hyperprior $1 slash tau$ ($a -> 0$) with the mode in $log tau$ therefore give the same updates. The second form is used here, so that the MAP and the sampler rely on the same distribution.
- *A different rate $bold(b_q)$.* The MAP looks for one maximum, whereas the sampler explores the whole posterior, including a possible second mode at $q_g$ close to 2 for sparse sources. The sampler needs $b_q = 1$, a mild preference for sparse shapes, to limit the weight of this mode. In the MAP, the same rate makes the shapes of the distributed regions too small and degrades their reconstruction. No common value suited both algorithms in our tests on a beam.
- *A flat hyperprior for `ARD`.* There is no shape to estimate, hence no dependence on the unit to remove. With $1 slash tau_(s i)$, the chains mix better, but the posterior median can lose its sparsity.
]

= Optimal Bayesian regularization <hyperparameter-updates>

The default algorithm, `MAP()`, maximizes the joint posterior by alternating closed-form updates of the hyperparameters and an IR step on $u$ @Aucejo2019a. The maximum is taken with respect to $log tau_n$ and $log tau_(s,g)$ (see the note #link(<hyperpriors>)[above]). With $M_g$ components in group $g$ and the hyperpriors $cal(G)(a, b)$, $a -> 0$, the updates read, for real data:

$
tau_n = (N + 2a) / (norm(r)_2^2 + 2b), quad
tau_(s,g) = (M_g + q_g a) / (norm(bold(v)_g)_(q_g)^(q_g) + q_g b),
$

and for complex data:

$
tau_n = (N + a) / (norm(r)_2^2 + b), quad
tau_(s,g) = (2M_g slash q_g + a) / (norm(bold(v)_g)_(q_g)^(q_g) + b).
$

The shape parameters $q_g$ are obtained by a one-dimensional minimization of the negative log-posterior on the interval `shape_bounds` (by default $[0.05, 2]$). In the real case, the objective is:

$ M_g log Gamma(1/q_g) - M_g/q_g log(tau_s / q_g) - (M_g + a_q - 1) log q_g + b_q q_g + tau_s / q_g sum_i |v_i|^q_g. $

Estimating $q_g$ lets the data decide between a sparse and a distributed reconstruction, which makes the method fully automatic.

== Normalized units <normalized-units>

A fixed $b$ is not neutral: its dimension is that of $norm(bold(r))_2^2$ or $norm(bold(v)_g)_(q_g)^(q_g)$, so that it is negligible for some units of the data and dominant for others. The dimension of $tau_(s,g)$ also changes with $q_g$, which makes the update of the shape depend on the unit of $bold(u)$. The Bayesian problems are therefore solved in normalized units:

$ bold(y) = s_y space.thin bold(y)', quad bold(u) = s_u space.thin bold(u)', quad bold(H) = s_y / s_u space.thin bold(H)', $

where $s_y$ is the root mean square of the (whitened) data and $s_u = s_y slash s_H$, $s_H$ being the root mean square of the norms of the columns of $bold(H)$. In these units, the mean power of the data is 1 and $b = 10^(-10)$. For $tau_n$, this stands for $b = 10^(-10) P$ in the original units, with $P = norm(bold(y))_2^2 slash N$ the mean power of the (whitened) data: $b$ only matters when the residual is of the order of $10^(-10)$ times the power of the data, i.e. for almost noiseless data, for which it keeps $tau_n$ finite. The results are given in the original units, with $tau_n = tau'_n slash s_y^2$ and $tau_(s,g) = tau'_(s,g) slash s_u^(q_g)$. Expressing the forces in N or kN, or the responses in m or µm, thus leads to the same reconstruction. When $bold(tau_s)$ is fixed by the user, the unit of $bold(u)$ is kept ($s_u = 1$). This applies to `MAP()`, to the relevance vector regression and to `Gibbs()`.

== Influence of the starting point <starting-point>

The joint posterior of $bold(u)$ and of the hyperparameters is not convex: it has several local modes, and the alternating updates converge to one that depends on the initial solution. The quality of this solution therefore influences the final result. By default, it is a Tikhonov solution whose parameter is selected by the L-curve; the keyword `init` of `solve` gives another rule or a value of the parameter:

```julia
#| eval: false
solve(prob, Bayesian(Lq(1.0)); init = GCV())
```

or a solution already computed, with any formulation, from which the alternating updates start directly:

```julia
#| eval: false
sol = solve(prob, Multiplicative(Lq(2.0)))
solve(prob, Bayesian(Lq(1.0)); init = sol)
```

A start that is too regularized is the most harmful. If the initial $bold(u)$ is much too small, the update of $tau_(s,g)$ increases the regularization, which reduces $bold(u)$ further: the iterations end in the degenerate mode $bold(u) approx bold(0)$, $tau_(s,g) -> infinity$. The initial shapes $q_g$, given by the prior, play the same role when they are estimated. The algorithm can meet its stopping criterion in such a mode: `sol.converged` is then true and no warning is displayed. In practice:

- check that the reconstructed field is not close to zero and that the residual is consistent with the noise level;
- compare the solutions obtained from two or three starting points (`LCurve()`, `GCV()`, `BayesEstimator()`), and from different initial shapes;
- start from the #link(<marginal-likelihood>)[empirical Bayes] solution, `init = solve(prob, f, EmpiricalBayes())` with fixed shapes, which does not depend on an initial parameter;
- give `R` when the noise level is known: with $tau_n$ fixed, one source of degeneracy disappears.

== Estimated or fixed hyperparameters

Each hyperparameter is either estimated (`Estimated()`) or fixed:

```julia
#| eval: false
Bayesian(prior)                                     # τs, q estimated; τn = 1 if R is given, estimated otherwise
Bayesian(prior; τn = Estimated())                   # R known up to a scale factor
Bayesian(Groups(...); τs = [τ₁, τ₂], q = Fixed())   # τs fixed per group, q from the prior
Bayesian(Lq(2.0); τn = 1.0, τs = 0.5, q = Fixed())  # all fixed: exact Gaussian posterior
```

With `R` the exact noise covariance, $tau_n = 1$; when only the relative variances are known, $tau_n$ is estimated as a global scale factor.

= Marginal likelihood: empirical Bayes <marginal-likelihood>

`MAP()` maximizes the joint posterior of $bold(u)$ and of the precisions. The updates of the precisions treat the current $bold(u)$ as if it were exactly known, which is the origin of the degenerate mode described #link(<starting-point>)[above]. The algorithm `EmpiricalBayes()` removes $bold(u)$ from the problem before estimating the precisions: it maximizes the *marginal likelihood* of the data, or evidence @MacKay1992,

$ p(bold(y) | tau_n, bold(tau_s)) = integral_bold(u) p(bold(y) | bold(u), tau_n) space.hair p(bold(u) | bold(tau_s)) dif bold(u), $ <eq-evidence>

multiplied by the #link(<hyperpriors>)[hyperpriors] of the precisions, then returns the posterior mean of $bold(u)$ given these precisions. The shapes must be fixed:

```julia
#| eval: false
f = Bayesian(Lq(0.5); q = Fixed())
sol = solve(prob, f, EmpiricalBayes())
sol = solve(prob, f, MAP(); init = sol) # joint MAP, started from this solution
```

Its main use is the second line: a starting point of `MAP()` that does not depend on an initial regularization parameter. Used alone, it is less accurate for sparse sources, since a posterior mean is less sparse than a mode.

== Gaussian priors

For $q_g = 2$, $bold(y)$ is a linear combination of Gaussian vectors, hence Gaussian, with zero mean and covariance:

$ bold(Sigma)_y = 1 / tau_n (bold(I) + bold(H) (bold(L)^sf(H) bold(D) bold(L))^(-1) bold(H)^sf(H)), quad bold(D) = "diag"(tau_(s,g) slash tau_n). $

Maximizing the marginal likelihood @eq-evidence amounts to minimizing $-2 log p(bold(y) | tau_n, bold(tau_s))$ for real data, or $-log p(bold(y) | tau_n, bold(tau_s))$ for complex data. Without their constant terms, $N log 2 pi$ and $N log pi$ respectively, both lead to the same criterion:

$ J = log abs(bold(Sigma)_y) + bold(y)^sf(H) bold(Sigma)_y^(-1) bold(y)
= -N log tau_n + log abs(bold(I) + bold(H) (bold(L)^sf(H) bold(D) bold(L))^(-1) bold(H)^sf(H)) + tau_n bold(y)^sf(H) (bold(y) - bold(H) hat(bold(u))), $ <eq-J>

where $hat(bold(u)) = bold(A)^(-1) bold(H)^sf(H) bold(y)$ and $bold(A) = bold(H)^sf(H) bold(H) + bold(L)^sf(H) bold(D) bold(L)$. The last term follows from the push-through identity. The quadratic term of $J$ favours a good fit, the determinant penalizes the models that could explain many other data.

*EM step.* Given the precisions, the posterior of $bold(u)$ is $cal(N)(bold(u)|hat(bold(u)), bold(Sigma))$ with $bold(Sigma) = bold(A)^(-1) slash tau_n$. The expectation–maximization algorithm replaces, in the updates of the #link(<hyperparameter-updates>)[MAP], the squared moduli by their posterior expectations:

$
abs(v_i)^2 &-> m_i = bb(E)[abs(v_i)^2] = abs(hat(v)_i)^2 + (bold(L) bold(Sigma) bold(L)^sf(H))_(i i), \
norm(bold(r))^2 &-> bb(E)[norm(bold(y) - bold(H u))^2] = norm(bold(y) - bold(H) hat(bold(u)))^2 + tr(bold(H) bold(Sigma) bold(H)^sf(H)).
$ <eq-moments>

For real and complex data alike, neglecting $b$, this gives $tau_(s,g) = M_g slash sum_i m_i$ and $tau_n = N slash bb(E)[norm(bold(r))^2]$. The posterior variances prevent the loop of the joint MAP: when $hat(bold(u))$ is small because the regularization is too strong, the variance $(bold(L) bold(Sigma) bold(L)^sf(H))_(i i)$ remains close to the prior variance $1 slash tau_(s,g)$, and $tau_(s,g)$ does not increase without reason.

The moments use the factorization of the last solve. With $bold(A) = bold(C)^sf(H) bold(C)$ (normal equations), $(bold(L) bold(A)^(-1) bold(L)^sf(H))_(i i) = norm(bold(C)^(-sf(H)) bold(L)^sf(H) bold(e)_i)^2$ and $tr(bold(H) bold(A)^(-1) bold(H)^sf(H)) = n_u - sum_i D_i (bold(L) bold(A)^(-1) bold(L)^sf(H))_(i i)$. With the Woodbury identity, $bold(K) = bold(H) bold(L)^(-1)$ and $bold(I) + bold(K) bold(D)^(-1) bold(K)^sf(H) = bold(C)^sf(H) bold(C)$, they are $1 slash D_i - t_i$ and $sum_i D_i t_i$, with $t_i = norm(bold(C)^(-sf(H)) bold(K) bold(e)_i)^2 slash D_i^2$.

== Non-Gaussian priors: a lower bound

For $q_g < 2$, the integral @eq-evidence has no closed form. The function $t |-> t^(q slash 2)$ being concave, it lies below its tangent at any $m_i > 0$:

$ abs(v_i)^q <= q / 2 m_i^(q slash 2 - 1) abs(v_i)^2 + (1 - q / 2) m_i^(q slash 2). $

Each prior is thus bounded from below by a Gaussian function of $v_i$, of precision $tau_s W_i$ with:

$ W_i = a space.hair m_i^((q - 2) slash 2), quad a = 1 "(real)" "or" q slash 2 "(complex)". $ <eq-eb-weights>

These are the #link("algorithms.html")[IR weights], with $sqrt(m_i)$ in place of $max(epsilon, abs(v_i))$. Integrating the bounds gives an upper bound $J_B >= J$ of the criterion, which is @eq-J with $bold(D) = "diag"(tau_(s,g) W_i slash tau_n)$ plus a term that depends on $tau_(s,g)$ and $m_i$ only. Since the expectation of the bound is minimal for $m_i = bb(E)[abs(v_i)^2]$, the same moments @eq-moments are used, and the update of $tau_(s,g)$ is that of the MAP with $sum_i m_i^(q slash 2)$ in place of $norm(bold(v)_g)_q^q$. No damping is needed: the variance keeps $m_i > 0$.

The gap $J_B - J$ depends on $q$. Comparing values of $J_B$ obtained with different shapes would therefore be misleading, and estimating $q$ by minimizing $J_B$ as well: this is why the algorithm requires `q = Fixed()`.

== Scale step

The EM algorithm is slow when a variance must change by several orders of magnitude, e.g. for a group without source or a very bad starting point. Every other iteration is therefore a majorization–minimization step @Wipf2011 on the scale $kappa_g$ of the variances $gamma_i = 1 slash (tau_(s,g) W_i)$ of each group.

The transformation $m_i -> kappa m_i$, $tau_(s,g) -> kappa^(-q_g slash 2) tau_(s,g)$ multiplies $gamma_i$ by $kappa$ and leaves the difference between $J_B$ and the Gaussian criterion @eq-J unchanged. Only the latter has to be reduced. It is the sum of:

- $log abs(bold(Sigma)_y)$, a concave function of the variances $(1 slash tau_n, bold(gamma))$, bounded from above by its tangent;
- $bold(y)^sf(H) bold(Sigma)_y^(-1) bold(y) = min_bold(u) {tau_n norm(bold(y) - bold(H u))^2 + sum_i abs(v_i)^2 slash gamma_i}$, bounded by the value at the current $hat(bold(u))$.

The sum of the two bounds has an explicit minimum:

$
kappa_g^2 = (sum_(i in g) abs(hat(v)_i)^2 slash gamma_i) / (M_g - sum_(i in g) (bold(L) bold(Sigma) bold(L)^sf(H))_(i i) slash gamma_i), quad
tau_n^2 <- (tau_n (N - tau_n tr(bold(H) bold(Sigma) bold(H)^sf(H)))) / norm(bold(y) - bold(H) hat(bold(u)))^2.
$ <eq-scale>

Both steps decrease $J_B$ (plus the small terms due to $b$). The iterations stop when two successive variations of $hat(bold(u))$ are below `tol`.

== Smoothing operators

- Square and invertible $bold(L)$: no change.
- Rectangular $bold(L)$ with independent rows, e.g. `diff_operator(n, 2)`: the prior is uniform in the null space of $bold(L)$. The criterion is then defined up to a constant that depends on $bold(L)$ only.
- Dependent rows, e.g. the square operator `diff_operator(n, 1)`: for $q_g = 2$, $M_g$ is replaced by the rank of $bold(L)_g$. For $q_g < 2$ and for `ARD`, the components of $bold(L u)$ cannot be independent and an `ArgumentError` is thrown.

== Is there a source in the data?

The value of the criterion, `sol.hyper.evidence`, can be compared with that of the model without source, $bold(y) tilde cal(N)(bold(y)|bold(0), bold(R) slash tau_n)$, given by `sol.hyper.evidence_null`:

$ J_0 = cases(N + N log(norm(bold(y))^2 slash N) quad & "if" tau_n "is estimated,", tau_n norm(bold(y))^2 - N log tau_n & "if" tau_n "is fixed,") $

for the data whitened by $bold(R)$. `solve` displays a warning when $J_0$ is not greater than the criterion. For $q_g < 2$, the criterion is overestimated: a weak source may be missed, but a source is not preferred by mistake because of the bound. When $bold(L)$ has a null space, the two values are not comparable and `evidence_null` is `NaN`.

= Relevance vector regression

The relevance vector regression assigns *one Gaussian prior precision per component* of $bold(v) = bold(L u)$, in the spirit of sparse Bayesian learning and the relevance vector machine @Tipping2001. This automatic relevance determination (ARD) prior is selected by `solve(prob, Bayesian(ARD()))`, or `Bayesian(ARD(L = D))` with a smoothing operator:

$
p(v_i | tau_i) prop exp(-phi tau_(s i) |v_i|^2), quad tau_(s i) tilde cal(G)(a_i, b),
$

with $phi = 1 slash 2$ for real data and $phi = 1$ for complex data. The hyperprior is flat, $a_i = 1$ (see #link(<hyperpriors>)[above]). The MAP alternates:

$
tau_(s i) = (a_i + k slash 2 - 1) / (phi |v_i|^2 + b), quad
bold(u) = (bold(H)^sf(H) bold(H) + bold(L)^sf(H) bold(Lambda) bold(L))^(-1) bold(H)^sf(H) bold(y), quad bold(Lambda) = bold(tau_s) / tau_n,
$

(and the update of $tau_n$ if estimated), where $k = 1$ for real and $k = 2$ for complex data and $bold(tau_s)$ is the vector of prior precisions. The precisions of the irrelevant components grow without bound, which drives them to zero: the prior is Gaussian component-wise, but the resulting estimate is sparse. The algorithm is initialized with $lambda = norm(2 bold(H)^sf(H) bold(y))_infinity$ @Kim2007.

*Difference with the relevance vector machine.* The default algorithm is a *joint* MAP: $tau_(s i)$ is updated from $|v_i|^2$ alone, $bold(u)$ being considered as known. The relevance vector machine @Tipping2001 maximizes the #link(<marginal-likelihood>)[marginal likelihood]: its updates contain the posterior variance, $1 slash tau_(s i) = |hat(v)_i|^2 + (bold(L) bold(Sigma) bold(L)^sf(H))_(i i)$. It is obtained with

```julia
#| eval: false
solve(prob, Bayesian(ARD()), EmpiricalBayes())
```

Both share the same solution only when the posterior variances are negligible. Without them, a component that becomes small is driven to zero and cannot come back; the joint MAP is thus sparser and faster, but can eliminate all the components of a distributed source. The EM algorithm needs thousands of iterations for the irrelevant components; the bounds of the #link(<eq-scale>)[scale step] are used for each component instead: $gamma_i^2 = |hat(v)_i|^2 slash z_i$ with $gamma_i = 1 slash tau_(s i)$ and $z_i = tau_(s i) (1 - tau_(s i) (bold(L) bold(Sigma) bold(L)^sf(H))_(i i))$.

#calepin.elements.callout(kind: "note")[
*Role of $bold(b)$: a floor on the variances.* With $a_i = 1$, the hyperprior carries no preference on $tau_(s i)$, and $b$ is only a numerical safeguard. Since $phi = k slash 2$, the update also reads

$ 1 / tau_(s i) = |v_i|^2 + b / phi. $

The prior variance of a component is its squared modulus, plus a floor $b slash phi$ ($2b$ for real data, $b$ for complex data), so that $tau_(s i) <= phi slash b$. Without it, the precision of a component that vanishes would be infinite. The floor acts as the hard bound $max(|v_i|^2, b slash phi)$, but it is smooth. With $b = 10^(-10)$ in #link(<normalized-units>)[normalized units], it is negligible for the components that contribute to the data.

`Gibbs()` needs $b > 0$ for another reason. With a flat hyperprior and $b = 0$, the marginal prior of $v_i$ is proportional to $|v_i|^(-(k + 2))$, which is not integrable at zero: the posterior would be improper.
]

= Full Bayesian inference <full-bayesian>

The MAP gives one value of each parameter. The full Bayesian inference explores instead the joint posterior $p(bold(u), tau_n, bold(tau_s), bold(q) | bold(y))$ by sampling it with a Markov chain Monte Carlo (MCMC) algorithm @Aucejo2018c: the chain gives the posterior median and credible intervals of the sources, and the posterior distributions of all the hyperparameters, shapes included. It is selected by the algorithm `Gibbs()`:

```julia
#| eval: false
sol = solve(prob, Bayesian(Groups(r1 => Lq(0.5), r2 => Lq(2.0))), Gibbs(nsamples = 5000, burnin = 2000))
sol.u       # posterior median
sol.hyper.q # posterior medians of the shapes
lo, up = credible_interval(sol)
```

== Hybrid Gibbs sampler

A Gibbs sampler draws each parameter in turn from its *full conditional* distribution, i.e. its distribution given the current values of all the others. Thanks to the Gamma hyperpriors, which are conjugate to the generalized Gaussian and normal distributions, the full conditionals of the precisions are Gamma distributions. With the notations of the #link(<hyperparameter-updates>)[MAP updates] ($k = 1$, $phi_g = 1 slash q_g$, $c = 1 slash 2$, $nu = N slash 2$ for real data; $k = 2$, $phi_g = c = 1$, $nu = N$ for complex data), one iteration reads:

+ for each group, draw the shape $q_g$ from $p(q_g | bold(u), tau_(s,g)) prop p(bold(v)_g | tau_(s,g), q_g) space.hair p(q_g)$, whose negative logarithm is the objective of the MAP update of $q_g$, with the rate $b_q = 1$;
+ for each group, draw $tau_(s,g) tilde cal(G)(a + k M_g slash q_g, space b + phi_g norm(bold(v)_g)_(q_g)^(q_g))$;
+ draw $tau_n tilde cal(G)(a + nu, space b + c norm(bold(y) - bold(H u))_2^2)$;
+ draw $bold(u)$ from $p(bold(u) | bold(y), tau_n, bold(tau_s), bold(q))$.

The hyperpriors are those of the #link(<hyperpriors>)[table above], $a -> 0$ for the precisions, whereas Ref.~@Aucejo2018c uses $a = 1$. The posterior of a shape can have two modes, one sparse and one distributed ($q_g$ close to 2), when the data do not exclude either. The rate $b_q = 1$ limits the weight of the second mode, but the exact sampler described below can still move slowly between both modes, or settle in the distributed one, for an isolated point force: check $hat(R)$ and compare the result with the MAP. `shape_bounds = (0.05, 1.0)` restricts the shapes of a group known to be sparse.

The MAP updates are the modes of the Gamma distributions of steps 2 and 3 with respect to $log tau_(s,g)$ and $log tau_n$: both algorithms rely on the same posterior, up to the rate $b_q$ of the shapes. Hyperparameters fixed in `Bayesian` are not drawn: with `q = Fixed()`, the sampler is that of the *extended* formulation of Ref.~@Aucejo2018c, and with fixed $tau_n$ and $bold(tau_s)$ that of its *standard* formulation.

/ Shape parameters: the full conditional of $q_g$ is not a standard distribution. It is sampled by a Hamiltonian Monte Carlo (HMC) update @Neal2011: $q_g$ is the position of a particle of potential energy $U(q_g) = -log p(q_g | dots)$ and Gaussian momentum $p$, the Hamiltonian dynamics is integrated by the leapfrog scheme (`leapfrog` steps, gradient of $U$ in closed form, Eq.~(B.4) of Ref.~@Aucejo2018c), and the end point is accepted with probability $min(1, e^(-Delta H))$. The gradient drives the particle towards the high-probability region, which avoids the random walk of a Metropolis–Hastings update. The truncation of the hyperprior to `shape_bounds` is handled by reflecting the trajectory on the bounds. The step size is adapted during the burn-in towards an acceptance probability of 0.65.

/ Sources: for $q_g != 2$, the full conditional of $bold(u)$ is not Gaussian either. As in Ref.~@Aucejo2018c, it is approximated by the Gaussian distribution centered on its mode $bold(mu)$, computed by the #link("algorithms.html")[IR algorithm] (warm-started from the previous mode), with the precision of the #link("uncertainty.html")[Gaussian approximation] of the IR fixed point:
  $ bold(u) tilde cal(N)(bold(u) | hat(bold(u)), tau_n^(-1) (bold(H)^sf(H) bold(H) + bold(L)^sf(H) bold(D) bold(L))^(-1)), $
  where $bold(D)$ gathers the weights of the last linear solve. The draw uses the same samplers as `posterior_samples` (Cholesky factor or perturbation–optimization). The inference is thus approximate for $q_g != 2$, and exact for Gaussian priors; an exact alternative is given below.

#calepin.elements.callout(kind: "warning")[
With estimated shapes, this approximation can make the shapes collapse on ill-posed problems. Where the mode $bold(mu)$ is close to zero, the IR weights $(q_g slash 2) space.thin max(epsilon, |v_i|)^(q_g - 2)$ are very large, so that the draws of $bold(u)$ are almost zero there. Many near-zero components then favour a smaller shape at the next draw of $q_g$, which makes the mode even sparser.

On the beam of the #link("../tutorials/uncertainty.html")[uncertainty tutorial], the shape of the distributed region falls from 2 to well below 1 whatever the starting point, while the sampler of the extended formulation (`q = Fixed()`) gives consistent credible intervals.

Correcting the approximation by a Metropolis–Hastings step, with the Gaussian distribution as independence proposal, does not help: in this dimension, the proposals are almost never accepted. The same mechanism makes the chain keep the support of its starting point: chains started from different reconstructions can sample different distributions, each of them passing the Geweke test (see the #link("../tutorials/full-bayesian.html#starting-the-chain")[full Bayesian inference tutorial]). Check the chains of the shapes (`sol.posterior.q`), and keep several chains, whose $hat(R)$ reveals this dependence (see #link("#initialization-output-and-convergence")[below]), before trusting a complete inference.
]

=== Exact draws of the sources: scale mixture

The approximation of the $bold(u)$-step can be avoided for any shape $0 < q_g <= 2$, by writing the generalized Gaussian prior as a *Gaussian scale mixture* @West1987 @Polson2014. With $alpha = q_g slash 2 in (0, 1]$, the function $t |-> e^(-t^alpha)$ is completely monotone; by Bernstein's theorem, it is the Laplace transform of the positive stable distribution of index $alpha$. Denoting by $S_alpha$ a positive random variable with this distribution, and by $f_alpha$ its density:
$
bb(E)[e^(-t S_alpha)] = integral_0^oo e^(-t s) f_alpha (s) dif s = e^(-t^alpha)
$
for $t >= 0$ ($S_(1 slash 2)$ is a Lévy variable, of density $f_(1 slash 2)(s) = e^(-1 slash (4 s)) slash (2 sqrt(pi) s^(3 slash 2))$; $S_1 = 1$).

 Setting $t = kappa |v|^2$ with $kappa = (phi_g tau_(s,g))^(2 slash q_g)$, so that $t^alpha = phi_g tau_(s,g) |v|^(q_g)$, and $sigma = kappa space.thin s$:
$ e^(-phi_g tau_(s,g) |v|^(q_g)) = integral_0^oo e^(-sigma |v|^2) g(sigma) dif sigma, $
where $g$ is the density of $kappa space.thin S_alpha$, with Laplace transform $e^(-phi_g tau_(s,g) t^alpha)$. The prior is thus a mixture of Gaussian kernels in $|v|^2$, for real and circular complex data alike. One latent precision $sigma_i$ is introduced per component of $bold(v)_g$. Its full conditional, $p(sigma_i | v_i) prop e^(-sigma_i |v_i|^2) g(sigma_i)$, is an *exponentially tilted stable* distribution, and given $bold(sigma)$ the prior of $bold(v)_g$ is Gaussian, $prop exp(-sum_i sigma_i |v_i|^2)$, so that the full conditional of $bold(u)$ is *exactly* Gaussian:
$ bold(u) tilde cal(N)(bold(mu)_sigma, tau_n^(-1) (bold(H)^sf(H) bold(H) + bold(L)^sf(H) bold(D)_sigma bold(L))^(-1)), quad D_(sigma,i) = sigma_i / (c tau_n), $
with $bold(mu)_sigma$ the solution of the corresponding weighted Tikhonov problem.

/ Tilted stable draws: the Laplace transform of $sigma_i$ is $exp(-phi_g tau_(s,g) ((lambda + t)^alpha - lambda^alpha))$, $lambda = |v_i|^2$, i.e. the $m$-th power of the same transform with $phi_g tau_(s,g) slash m$. $sigma_i$ is thus drawn as the sum of $m = ceil(phi_g tau_(s,g) |v_i|^(q_g))$ independent variables, each by rejection from $(phi_g tau_(s,g) slash m)^(1 slash alpha) S_alpha$ with acceptance probability $e^(-lambda x) >= e^(-1)$ on average (fast rejection @Hofert2011), $S_alpha$ being drawn by Kanter's representation @Kanter1975. Since $sum_i phi_g tau_(s,g) |v_i|^(q_g) approx k M_g slash q_g$ at the mode of $tau_(s,g)$, an iteration costs about $k M_g slash q_g$ stable draws per group.
/ Special cases: for $q_g = 1$ ($alpha = 1 slash 2$), $w_i = 2 sigma_i$ follows the inverse Gaussian distribution $cal(I G)(tau_(s,g) slash |v_i|, tau_(s,g)^2)$, as in the Bayesian Lasso @Park2008 (circular complex: @Kyung2010), drawn directly; for $q_g = 2$, $sigma_i = phi_g tau_(s,g)$ and no latent variable is needed.
/ Order of an iteration: the shapes (HMC), signal and noise precisions are drawn from their full conditionals given $bold(u)$, the latent variables being integrated out (the same as above), then $bold(sigma)$ and $bold(u)$: the block $(bold(sigma), bold(u))$ leaves $p(bold(u), bold(sigma) | tau_n, bold(tau_s), bold(q))$ invariant, so that the chain samples the exact posterior, complete formulation included. Each iteration costs one linear solve, instead of an IR loop.

/ Joint draw of the shape and the signal precision: when both are estimated, $q_g$ is drawn (HMC) from its full conditional with $tau_(s,g)$ integrated out. With the Gamma hyperprior, $integral_0^oo tau^(alpha - 1) e^(-beta tau) dif tau = Gamma(alpha) slash beta^alpha$, $alpha = a + k M_g slash q_g$, $beta = b + phi_g norm(bold(v)_g)_(q_g)^(q_g)$, so that the potential energy becomes $M_g log Gamma(k slash q_g) - (k M_g slash q_g) log phi_g - (a_q + M_g - 1) log q_g + b_q q_g - log Gamma(alpha) + alpha log beta$; $tau_(s,g)$ is then drawn from its Gamma full conditional. This removes the posterior correlation between $q_g$ and $tau_(s,g)$.
/ Scale moves: the transformation $bold(u)_g -> t bold(u)_g$, $tau_(s,g) -> t^(-q_g) tau_(s,g)$, $t > 0$, leaves the prior energy $phi_g tau_(s,g) norm(bold(L)_g bold(u)_g)_(q_g)^(q_g)$ invariant. Drawing $t$ from $pi(gamma_t (x)) |J_t| dif t slash t$, with $dif t slash t$ the Haar measure of the multiplicative group, leaves the posterior invariant (generalized Gibbs step @Liu2000). With $d_g$ the real dimension of $bold(u)_g$, $|J_t| = t^(d_g - q_g)$, and the density of $s = log t$ is $log p(s) = -c tau_n norm(bold(y) - bold(H) bold(u)(e^s))^2 - b tau_(s,g) e^(-q_g s) + (d_g - k M_g - q_g a) s$, where the squared residual is a quadratic polynomial in $t$ (three residual evaluations); $s$ is drawn by slice sampling. The move displaces $bold(u)_g$ and $tau_(s,g)$ together along the ridge of the centred parameterization. It requires disjoint regions $bold(u)_g$, which is the case of `Groups`.

#calepin.elements.callout(kind: "note")[
On the beam of the #link("../tutorials/full-bayesian.html")[full Bayesian inference tutorial], the posterior of the shape of a group of point forces piles up against the lower bound of `shape_bounds`: about a third of the draws lie within 0.01 of it, whatever the bound. The shape is not identified below about 0.1, and its credible interval mostly reflects the bound. Lowering the bound also slows down the mixing: when $q_g -> 0$, the latent precisions of the near-zero components become extreme and pin them, so that the effective sample sizes of $q_g$ and $tau_(s,g)$ fall from several hundreds (bound 0.05, the default, as in Ref.~@Aucejo2019a) to a few tens (bound 0.01) for 20 000 iterations. Check `sol.hyper.ess_q` and `sol.hyper.ess_τs`.
]

This sampler is selected by `Gibbs(u_step = ScaleMixture())`; it requires $0 < q_g <= 2$ (and `shape_bounds` within $(0, 2]$ for estimated shapes). The default, `u_step = ModeApproximation()`, keeps the sampler of Ref.~@Aucejo2018c.

```julia
#| eval: false
alg = Gibbs(u_step = ScaleMixture(), nsamples = 5000, burnin = 1000)
sol = solve(prob, Bayesian(Groups(r1 => Lq(0.5), r2 => Lq(2.0)); q = Fixed()), alg)
sol = solve(prob, Bayesian(Lq(1.0)), alg) # shapes estimated
```

The exact posterior differs from the Gaussian approximation in two ways. Its credible intervals are wider, since the approximation gives almost zero variances to the components of the mode close to zero. And its median is not sparse: the posterior median of a sparsity-promoting prior spreads over the components that the data do not determine, unlike its MAP. With estimated shapes on ill-posed problems, the exact posterior of the shapes is also wider and less sparse than the chains of the approximate sampler, which depend on their starting point.

With an `ARD` prior, the same scheme draws the element-wise precisions $tau_(s i) tilde cal(G)(a + k slash 2, space b + phi |v_i|^2)$, then $tau_n$, then $bold(u)$, whose full conditional is exactly Gaussian (the prior is Gaussian component-wise): all the conditionals are standard and the sampler is exact.

== Initialization, output and convergence

/ Initialization: the chain starts from the solution of any formulation, given by the keyword `init` of `solve` (a formulation, solved first, or an `InverseSolution`): its $bold(u)$ and noise precision `hyper.τn` give $bold(u)^((0))$ and $tau_n^((0))$, the signal precisions start at the mode of their full conditional given $bold(u)^((0))$ and the shapes $q_g^((0))$ of the prior. By default, as in Ref.~@Aucejo2018c, the chain starts from the MAP of the formulation with the shapes fixed at the values $q_g^((0))$ of the prior (`q = Fixed()`), or from the relevance vector regression for an `ARD` prior. The shapes are not estimated at this stage: with estimated shapes, the MAP can be a degenerate mode ($bold(u) approx 0$, $q_g$ at its lower bound). The chain does not easily leave the neighborhood of its starting point: a smooth start (e.g. a Tikhonov solution) can keep it away from a sparse solution during the whole burn-in.

/ Several chains: `Gibbs(; nchains)` (4 by default) runs several chains in parallel, on the Julia threads. The first one starts as above; each other one starts from an over-dispersed perturbation of it @Gelman1992, $bold(u)^((0)) + s bold(z)$, $bold(z) tilde cal(N)(bold(0), bold(I))$, with $s$ such that $norm(bold(H) s bold(z))^2 = N slash tau_n^((0))$ (one noise level of additional misfit, whatever the sparsity of the start), and $tau_n^((0)) e^zeta$, $zeta tilde cal(N)(0, 1)$. The perturbation changes the support of a sparse start, while keeping a reasonable fit of the data: a larger one can drive a chain into the degenerate state $bold(u) approx bold(0)$, $tau_(s,g) -> oo$, $tau_n approx N slash norm(bold(y))^2$, which it does not leave. A vector `init` gives instead one starting point per chain. Each chain has its own random number generator, seeded from `Gibbs(; rng)`, so that the result does not depend on the number of threads.

/ Output: the first `burnin` iterations of each chain are discarded, then one iteration every `thin` is kept until `nsamples` draws. The draws of the chains are pooled: `sol.u` is the posterior median (entry by entry, real and imaginary parts separately for complex data), `sol.hyper` holds the posterior medians of $tau_n$, $bold(tau_s)$ and $bold(q)$, and `sol.posterior` the chains, one after the other. `posterior_std`, `posterior_covariance`, `posterior_samples` and `credible_interval` then use the draws of the chain instead of the Gaussian approximation.

/ Convergence: three diagnostics of each sampled hyperparameter are returned in `sol.hyper`, following Ref.~@Vehtari2021. Each chain is split in two halves, so that a trend within a chain shows as a disagreement between chains, and the draws are replaced by the normal scores of their ranks, $Phi^(-1)((r - 3 slash 8) slash (S + 1 slash 4))$ ($r$: rank among the $S$ draws), which makes the diagnostics robust to heavy tails. The *potential scale reduction* `rhat_*` @Gelman1992 compares the variance $W$ within the $m$ split chains of length $n$ with the variance $B slash n$ of their means: $hat(R) = sqrt(((n - 1) slash n space W + B slash n) slash W)$, the maximum of its values for the rank-normalized draws (bulk) and for the folded draws $|x - "median"|$ (tail). $hat(R) approx 1$ for chains that sample the same distribution; with several chains, `sol.converged` requires $hat(R) < 1.01$ for every sampled hyperparameter. The *effective sample size* `ess_*` is the number of independent draws carrying the same information as the correlated chains, $N slash tau$, with $tau = -1 + 2 sum_k (hat(rho)_(2k) + hat(rho)_(2k+1))$ computed from the autocorrelations $hat(rho)_t$ combined over the chains (sum truncated and made monotone by Geyer's initial positive sequence). The *Geweke z-score* `geweke_*` (of the worst chain) compares the means of the first 10 % and of the last 50 % of a chain @Geweke1992: it is the convergence criterion of a single chain ($abs(z) < 2$), which cannot reveal a dependence on the starting point. `solve` warns when the criterion fails or an effective sample size is below 100: a longer burn-in or chain is then needed, or the chains sample different regions of the posterior. Frequency-by-frequency problems run their chains independently at each frequency, in parallel, and the warning gathers the frequencies concerned.

#bibliography("/refs.bib", title: [References], style: "ieee")
