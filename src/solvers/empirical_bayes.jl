# Empirical Bayes: maximization of the marginal likelihood (evidence) -------------------------------
#
# The unknown u is integrated out, and the hyperparameters θ = (τn, τs) maximize p(y | θ) p(θ), for fixed shapes q (type-II maximum likelihood; MacKay, Neural Comput. 1992; Tipping, JMLR 2001). The field returned is the posterior mean given θ.
#
# Gaussian case (q = 2, D = τs/τn). With Σy = (I + H (LᴴDL)⁻¹ Hᴴ)/τn, real and circular complex data lead to the same criterion, -2 log p(y | θ) (real) or -log p(y | θ) (complex) up to the constant N log 2π or N log π:
#     J = log|Σy| + yᴴ Σy⁻¹ y = -N log τn + log|I + H (LᴴDL)⁻¹ Hᴴ| + τn yᴴ(y - H û)
# EM algorithm, the complete data being (y, u): with mᵢ = E|vᵢ|² = |v̂ᵢ|² + (LΣLᴴ)ᵢᵢ, the updates are those of the MAP (`signal_precision`, `noise_precision`) in which |vᵢ|² is replaced by mᵢ and ‖y - Hu‖² by E‖y - Hu‖² = ‖y - Hû‖² + tr(HΣHᴴ).
#
# q < 2. t ↦ t^(q/2) is concave, hence, for any mᵢ > 0, |vᵢ|^q ≤ (q/2) mᵢ^(q/2-1) |vᵢ|² + (1 - q/2) mᵢ^(q/2): the prior is bounded from below by a Gaussian function of precision τs Wᵢ, Wᵢ = a mᵢ^((q-2)/2) (a = 1 real, q/2 complex: `weight_scale`), and the marginal likelihood by that of a Gaussian model. Each step (bound, E-step, M-step) decreases the upper bound J_B of J, whose optimal mᵢ is E|vᵢ|²: same loop, the weights being those of the IR algorithm with the posterior second moment in place of the damped |v̂ᵢ|².
#
# Scale step. EM is slow (sublinear) when the variances must change by orders of magnitude: group without source, bad starting point. Every other iteration is therefore a majorization–minimization (MM) step on the scales of the groups. With γᵢ = 1/(τs Wᵢ) the prior variances, J_B - log|Σy| - yᴴΣy⁻¹y is invariant by mᵢ → κ mᵢ, τs → κ^(-q/2) τs, which multiplies the γᵢ of the group by κ (the mode in log τs of the bound has this invariance, as the model itself with u → √κ u). Only the Gaussian criterion depends on κ_g and τn:
#     log|Σy| is a concave function of the variances (1/τn, γ), hence bounded by its tangent, of slopes
#         ∂log|Σy|/∂γᵢ = τᵢ (1 - τᵢ (LΣLᴴ)ᵢᵢ), τᵢ = 1/γᵢ,      ∂log|Σy|/∂(1/τn) = τn (N - τn tr(HΣHᴴ)),
#     yᴴ Σy⁻¹ y ≤ τn ‖y - Hû‖² + Σᵢ |v̂ᵢ|²/γᵢ, with equality at the current point,
# and the minimum of the sum is explicit: κ_g² = Σᵢ τᵢ|v̂ᵢ|² / (M_g - Σᵢ τᵢ (LΣLᴴ)ᵢᵢ), τn² = τn (N - τn tr(HΣHᴴ)) / ‖y - Hû‖². The hyperprior adds (q/2)(b/c) τs to the numerator (κ^(-q/2) ≤ 1 + (q/2)(1/κ - 1)), and b/c to ‖y - Hû‖².
#
# Hyperpriors p(log τ) ∝ exp(-bτ): the quantity that decreases is J_B + (b/c)(τn + Σ_g τs_g).

"""
Smoothing operators of the groups, for the marginal likelihood.

**Fields**
- `count` - `Vector{Int}`: number of independent components of `L_g U_g` (rank of `L_g` times the number of samples)
- `logdet` - `Float64`: sum of the logarithms of the non-zero squared singular values of the global operator
- `nfree` - `Int`: dimension of the null space of the global operator
"""
struct OperatorRanks
    count::Vector{Int}
    logdet::Float64
    nfree::Int
end

operator_ranks(ranks, n, ns) =
    OperatorRanks([ns * r.rank for r in ranks], ns * sum(r -> r.logdet, ranks), ns * (n - sum(r -> r.rank, ranks)))

group_ranks(G::Groups) = [operator_rank(t.L, length(rows)) for (rows, t) in zip(G.rows, G.terms)]

# Checks done once per call, before the threaded loop over the samples (`check_formulation`, solvers/strategy.jl)
function check_empirical_bayes(f::Bayesian, nu)
    f.prior isa ARDPrior || f.q isa Fixed ||
        throw(ArgumentError("the algorithm `EmpiricalBayes` does not estimate the shapes: for q < 2, it maximizes a lower bound of the marginal likelihood, whose gap depends on q, so that its value cannot be used to compare shapes. Use `Bayesian(prior; q = Fixed())`, or start `MAP()` from the solution obtained with fixed shapes"))
    G = groups(f.prior, nu)
    for (t, r) in zip(G.terms, group_ranks(G))
        evidence_shape(t) == 2 && !(t isa ARD) && continue
        r.rank == r.rows || throw(ArgumentError("the rows of the smoothing operator must be linearly independent for an `ARD` prior or a shape q < 2 with the algorithm `EmpiricalBayes` (rank $(r.rank) for $(r.rows) rows): remove the redundant rows (e.g. take `L[1:n-1, :]` for the square, singular operator `L = diff_operator(n, 1)`), or use q = 2"))
    end
    return nothing
end

evidence_shape(t::NormTerm) = shape(t)
evidence_shape(::ARD) = 2.0

"""
    solve_joint(prob, f::Bayesian, EmpiricalBayes(); R = nothing, precision = false, tol = 1e-8, maxiter = 1000, init = nothing, trace = false)

Empirical Bayes estimation: the noise and signal precisions maximize the marginal likelihood of the data, `u` being integrated out, and `u` is the posterior mean given these precisions. EM algorithm for `Lq` priors of fixed shapes, alternated with a step on the scales of the groups (MM), MM algorithm for an [`ARD`](@ref) prior. The problem is solved in normalized units (see [`normalization`](@ref)).

**Inputs**
- `prob` - `InverseProblem`: inverse problem
- `f` - `Bayesian`: Bayesian formulation, with `q = Fixed()` for `Lq` priors
- `R` - noise covariance (see [`solve`](@ref)), `nothing` if not provided
- `precision` - `Bool`: also return the posterior precision `τn (H̃ᴴH̃ + LᴴDL)` and the posterior model (see [`solve`](@ref)); exact for `q = 2` and for an `ARD` prior, given the hyperparameters
- `tol` - `Real`: tolerance on the relative `ℓ1` variation of `u`
- `maxiter` - `Integer`: maximum number of iterations (5000 by default for an `ARD` prior)
- `init` - `Nothing`, `Real`, `ParameterChoice` or `AbstractMatrix`: initial Tikhonov parameter, rule selecting it or initial field, as for `MAP()` or the element-wise algorithm

**Outputs**
- `sol` - `InverseSolution`: posterior mean, parameters `λ = τs/τn`, hyperparameters in `sol.hyper` (`τn`, `τs`, `q` for `Lq` priors, `evidence`, `evidence_null`, see [`EmpiricalBayes`](@ref)), convergence information and, if requested, posterior precision
"""
function solve_joint(prob::InverseProblem, f::Bayesian, ::EmpiricalBayes; R = nothing, precision = false, tol = 1e-8, maxiter = 1000, init = nothing, trace = false)
    c, reg = setup(prob, f.prior, R)
    s = normalization(c, f.τs)
    cn = normalize_cache(c, s)
    start = first_init(map_init(starting_point(init, c), cn, reg, s))
    return evidence_solve(prob, f, cn, c, s, reg, noise_spec(f.τn, R), posterior_request(precision), tol, maxiter, start, recorder(trace))
end

function solve_joint(prob::InverseProblem, f::Bayesian{<:ARDPrior}, ::EmpiricalBayes; R = nothing, precision = false, tol = 1e-8, maxiter = 5000, init = nothing, trace = false)
    c, reg = setup(prob, f.prior, R)
    s = normalization(c, f.τs)
    return ard_evidence_solve(prob, normalize_cache(c, s), c, s, reg, noise_spec(f.τn, R), posterior_request(precision), tol, maxiter, elementwise_init(starting_point(init, c), s), recorder(trace))
end

# `map_init` also gives the parameter of the IR fixed point of the MAP, not used here
first_init(init::Tuple) = init[1]
first_init(U::AbstractMatrix) = U

# Starting point: field, weights and noise precision of a Gaussian model, left in `sys` by its last solve.
# Tikhonov solution of parameter λ0, and most probable noise precision given λ0
function evidence_start(init, sys, reg, ranks, τnspec)
    c = sys.c
    U, λ0 = initial_solution(sys, reg, init)
    D = fill(oftype(real(zero(eltype(c))), λ0), reg.nout, c.ns)
    return U, D, initial_noise_precision(τnspec, sys, D, ndata(c))
end
# Field given by the user: precisions of the Gaussian prior and of the noise given this field. The solve only provides the variances, the field is kept
function evidence_start(U::AbstractMatrix, sys, reg, ranks, τnspec)
    c = sys.c
    F = field(eltype(c))
    V = apply(reg.L, U)
    τn = update_noise_precision(τnspec, F, ndata(c), residual_norm2!(sys, U))
    D = similar(V, real(eltype(V)))
    for (g, rows) in enumerate(reg.rows)
        D[rows, :] .= signal_precision(F, view(V, rows, :), 2.0, ranks.count[g]) / τn
    end
    weighted_solve!(similar(U), sys, D)
    return copy(U), D, τn
end

operator_ranks(reg, c) = operator_ranks([operator_rank(t.L, group_width(t.L, rows)) for (t, rows) in zip(reg.terms, reg.rows)], c.nu, c.ns)
group_width(::UniformScaling, rows) = length(rows)     # square operator
group_width(L::AbstractMatrix, rows) = size(L, 2)

# Weights W = a m^((q-2)/2), without damping: the posterior second moments m are positive. `floatmin` only protects from an underflow
function moment_weights!(W, reg, m, q, F)
    for (g, rows) in enumerate(reg.rows)
        a = weight_scale(F, q[g])
        @views @. W[rows, :] = a * max(m[rows, :], floatmin(Float64))^((q[g] - 2) / 2)
    end
    return W
end

# Function barrier (see `ir_solve`); `c`: cache of the normalized problem, `c0`: cache of the original one, `s`: scales
function evidence_solve(prob, f, c, c0, s, reg, τnspec0, request, tol, maxiter, init, rec)
    maxiter >= 1 || throw(ArgumentError("maxiter must be ≥ 1"))
    τnspec = normalized_noise(τnspec0, s)
    F = field(eltype(c))
    q = Float64[evidence_shape(t) for t in reg.terms]
    N = ndata(c)
    ranks = operator_ranks(reg, c)

    sys = linear_system(c, reg.L)
    U, D, τn = evidence_start(init, sys, reg, ranks, τnspec)
    Unew, Vbuf, B = similar(U), smoothing_buffer(reg.L, U), moment_buffer(sys)
    σ2, W, m = similar(D), similar(D), similar(D)
    b = HYPER_B / misfit_factor(F)
    τs = initial_signal_precision(f.τs, ones(ngroups(reg)), ngroups(reg))

    history = sizehint!(Float64[], maxiter)
    converged = false
    for k in 1:maxiter
        # second moments of L u and of the residual
        t = posterior_moments!(σ2, sys, D, τn, B)
        V, r2 = apply!(Vbuf, reg.L, U), residual_norm2!(sys, U)
        if isodd(k)     # EM step: precisions and weights from the moments
            @. m = abs2(V) + σ2
            for (g, rows) in enumerate(reg.rows)
                τs[g] = update_signal_precision(f.τs, F, view(m, rows, :), q[g], τs[g], ranks.count[g])
            end
            τn = update_noise_precision(τnspec, F, N, r2 + t)
        else            # MM step: scales of the groups (D τn: prior precisions of the last solve)
            for (g, rows) in enumerate(reg.rows)
                κ = @views scale_factor(f.τs, V[rows, :], σ2[rows, :], D[rows, :], τn, ranks.count[g], q[g] / 2 * b * τs[g])
                m[rows, :] .*= κ
                τs[g] *= κ^(-q[g] / 2)
            end
            τn = mm_noise_precision(τnspec, τn, N, t, r2, b)
        end
        moment_weights!(W, reg, m, q, F)
        λ = τs ./ τn
        scale_weights!(D, W, λ, reg)
        weighted_solve!(Unew, sys, D)
        crit = relative_change(Unew, U)
        push!(history, crit)
        U, Unew = Unew, U
        record!(rec, sys, reg, U, λ, τn, τs, q)
        if crit < tol && k > 1 && history[k - 1] < tol          # for both kinds of steps
            converged = true
            break
        end
    end
    logD = sum(ranks.count[g] * log(τs[g] / τn) + (q[g] == 2 ? 0.0 : sum(log, view(W, reg.rows[g], :))) for g in eachindex(q))
    J = gaussian_evidence(sys, U, τn, logD, ranks) + sum(bound_gap(F, q[g], τs[g], view(m, reg.rows[g], :), view(W, reg.rows[g], :)) for g in eachindex(q))
    evidence = (evidence = physical_evidence(J, N, ranks, s), evidence_null = null_evidence(τnspec0, c0, ranks))
    # back to the units of the problem
    τn, τs = physical_noise(τnspec0, τn, s), physical_signal(τs, q, s)
    Q, post = posterior_output(request, c0, reg.L, physical_weights(D, s), τn)
    return InverseSolution(output_shape(prob, physical_unknown(U, s)), τs ./ τn, (; τn, τs, q, evidence...), length(history), converged, history, Q, post, solver_weights(reg, W, τs ./ τn, q, s), solver_trace(rec, reg, s))
end

# Scale κ of the prior variances of a group (1 for a precision fixed by the user)
function scale_factor(::Estimated, V, σ2, D, τn, count, b)
    a, z = float(b), float(count)
    for i in eachindex(V, σ2, D)
        a += τn * D[i] * abs2(V[i])
        z -= τn * D[i] * σ2[i]
    end
    return z > 0 ? sqrt(a / z) : 1.0       # z ≥ 0 up to rounding errors: no information on the scale
end
scale_factor(τspec, V, σ2, D, τn, count, b) = 1.0

# M-step of a group from the second moments m: E|v|^q is replaced by its bound, m^(q/2), and the number of components by the rank of L_g
update_signal_precision(::Estimated, F, m, q, τ, count) = signal_precision(F, Iterators.map(sqrt, m), q, count)
update_signal_precision(τspec, F, m, q, τ, count) = τ

# Criterion J of the Gaussian model of the last solve of `sys` (see above). For an operator with a null space, improper prior, uniform in the null space: J is defined up to a constant that depends on L only.
gaussian_evidence(sys, U, τn, logD, ranks) =
    -(ndata(sys.c) - ranks.nfree) * log(τn) + logdet_ratio(sys, logD, ranks.logdet) + τn * marginal_quadratic(sys.c, U)

# Contribution of a group to J_B - J(Gaussian model): -1/c Σᵢ [log p_q(τs) - φ τs (1 - q/2) mᵢ^(q/2) - log p_2(τs Wᵢ)], p being the normalization constants of the priors
function bound_gap(F, q, τs, m, W)
    q == 2 && return 0.0
    k, φ, c = prior_dimension(F), prior_factor(F, q), misfit_factor(F)
    logp = log_normalization(F, q) + k / q * log(τs)
    return -sum(((mᵢ, w),) -> logp - φ * τs * (1 - q / 2) * mᵢ^(q / 2) - c * log(c * τs * w / π), zip(m, W)) / c
end
log_normalization(::RealField, q) = (1 - 1 / q) * log(q) - log(2) - loggamma(1 / q)
log_normalization(::ComplexField, q) = log(q) - log(2π) - loggamma(2 / q)

# y = s_y y′, u = s_u u′: p(y) = p′(y′) / s_y^(kN), and s_u^(k nfree) for the uniform density in the null space of L
physical_evidence(J, N, ranks, s::Normalization) = J + 2N * log(s.y) - 2ranks.nfree * log(s.u)

# Criterion of the model without source, y ~ N(0, R/τn), not comparable (NaN) for an improper prior
function null_evidence(τnspec, c, ranks)
    ranks.nfree == 0 || return NaN
    y2 = sum(abs2, c.y)
    return null_evidence(τnspec, y2, ndata(c))
end
null_evidence(::Estimated, y2::Real, N::Integer) = N + N * log(y2 / N)
null_evidence(τn::Real, y2::Real, N::Integer) = float(τn * y2 - N * log(τn))

# ARD prior: one variance γᵢ = 1/τᵢ per component of L u, Gaussian criterion J. The EM algorithm converges sublinearly for the irrelevant components (γᵢ → 0, thousands of iterations): MM algorithm only, with the bounds of the scale step above and the slopes zᵢ = τᵢ (1 - τᵢ (LΣLᴴ)ᵢᵢ), whose minimum is γᵢ² = (|v̂ᵢ|² + b/c)/zᵢ. Same stationary points as EM, and J + (b/c)(τn + Σᵢ τᵢ) decreases.
function ard_evidence_solve(prob, c, c0, s, reg, τnspec0, request, tol, maxiter, init, rec)
    maxiter >= 1 || throw(ArgumentError("maxiter must be ≥ 1"))
    τnspec = normalized_noise(τnspec0, s)
    b = HYPER_B / misfit_factor(field(eltype(c)))
    N = ndata(c)
    ranks = operator_ranks(reg, c)

    sys = linear_system(c, reg.L)
    U, D, τn = evidence_start(ard_start(init, c, reg), sys, reg, ranks, τnspec)
    Unew, Vbuf, B, σ2 = similar(U), smoothing_buffer(reg.L, U), moment_buffer(sys), similar(D)
    τs = D .* τn

    history = sizehint!(Float64[], maxiter)
    converged = false
    for _ in 1:maxiter
        t = posterior_moments!(σ2, sys, D, τn, B)
        V = apply!(Vbuf, reg.L, U)
        # slopes z > 0, up to rounding errors
        @. τs = sqrt(max(τs * (1 - τs * σ2), floatmin(Float64)) / (abs2(V) + b))
        τn = mm_noise_precision(τnspec, τn, N, t, residual_norm2!(sys, U), b)
        D .= τs ./ τn
        weighted_solve!(Unew, sys, D)
        crit = relative_change(Unew, U)
        push!(history, crit)
        U, Unew = Unew, U
        record!(rec, sys, reg, U, D, τn, τs)
        if crit < tol
            converged = true
            break
        end
    end
    J = gaussian_evidence(sys, U, τn, sum(log, D), ranks)
    evidence = (evidence = physical_evidence(J, N, ranks, s), evidence_null = null_evidence(τnspec0, c0, ranks))
    τn, τs, D = physical_noise(τnspec0, τn, s), physical_signal(τs, 2, s), physical_weights(D, s)
    Q, post = posterior_output(request, c0, reg.L, D, τn)
    return InverseSolution(output_shape(prob, physical_unknown(U, s)), D, (; τn, τs, evidence...), length(history), converged, history, Q, post, solver_weights(reg, ones(size(D)), D), solver_trace(rec, reg, s))
end

ard_start(U::AbstractMatrix, c, reg) = U
ard_start(init, c, reg) = initial_lambda(init, c, reg)

mm_noise_precision(::Estimated, τn, N, t, r2, b) = sqrt(τn * (N - τn * t) / (r2 + b))
mm_noise_precision(τspec::Real, τn, N, t, r2, b) = float(τspec)
