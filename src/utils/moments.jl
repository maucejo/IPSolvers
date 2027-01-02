# Posterior second moments of L u (marginal likelihood, `solvers/empirical_bayes.jl`) ---------------
#
# Given the weights D and the noise precision, the posterior of u is N(û, Σ), Σ = A⁻¹/τn, A = HᴴH + LᴴDL. The updates of the hyperparameters need the variances (L Σ Lᴴ)ᵢᵢ and the trace of H A⁻¹ Hᴴ (effective number of parameters), obtained from the factorization left in the workspace of the linear system by its last solve:
#   * normal equations, A = UᴴU:            (L A⁻¹ Lᴴ)ᵢᵢ = ‖U⁻ᴴ Lᴴ eᵢ‖²,   tr(H A⁻¹ Hᴴ) = n - Σᵢ Dᵢ (L A⁻¹ Lᴴ)ᵢᵢ
#   * Woodbury, M = I + K D⁻¹ Kᴴ = UᴴU, K = H L⁻¹:
#                                           (L A⁻¹ Lᴴ)ᵢᵢ = 1/Dᵢ - tᵢ,   tᵢ = ‖U⁻ᴴ K eᵢ‖²/Dᵢ²,   tr(H A⁻¹ Hᴴ) = Σᵢ Dᵢ tᵢ
#     (no solve with L is needed: L A⁻¹ Lᴴ = (KᴴK + D)⁻¹)
#   * sparse operators: (L A⁻¹ Lᴴ)ᵢᵢ by blocks of columns of Lᴴ; Σ is never formed.

# Number of columns of Lᴴ solved at once for a sparse operator
const MOMENT_BLOCK = 64

check_factor(ok::Bool) = ok ||
    error("the posterior precision is numerically indefinite (weights spanning too many orders of magnitude, e.g. L ≠ I with all the components of L u driven to zero): the posterior variances needed by the algorithm `EmpiricalBayes` are not available, use another algorithm or another starting point (`init`)")

"""
    moment_buffer(sys)

Workspace of [`posterior_moments!`](@ref), allocated once per resolution.

**Inputs**
- `sys` - `DenseSystem` or `SparseSystem`: linear system

**Outputs**
- `B` - `Matrix`: buffer
"""
moment_buffer(sys::NormalSystem) = similar(sys.A, size(sys.A, 1), operator_rows(sys.Lt, sys.A))
moment_buffer(sys::WoodburySystem) = similar(sys.KD)
moment_buffer(sys::SparseSystem) = similar(sys.x, size(sys.A, 1), min(MOMENT_BLOCK, size(sys.Lt, 2)))

operator_rows(::Nothing, A) = size(A, 1)
operator_rows(Lt, A) = size(Lt, 2)

# B = Lᴴ, with Lt = Lᵀ
function load_adjoint!(B, ::Nothing)
    fill!(B, 0)
    for i in axes(B, 1)
        B[i, i] = 1
    end
    return B
end
load_adjoint!(B, Lt::SparseMatrixCSC) = load_adjoint!(B, Lt, axes(Lt, 2))
function load_adjoint!(B, Lt::SparseMatrixCSC, cols)
    fill!(B, 0)
    for (j, i) in enumerate(cols), k in nzrange(Lt, i)
        B[rowvals(Lt)[k], j] = conj(nonzeros(Lt)[k])
    end
    return B
end

"""
    posterior_moments!(σ2, sys, D, τn, B = moment_buffer(sys))

Posterior variances of the components of `L u` and effective number of parameters, for the weights `D` of the last solve of `sys`, whose factorization is reused: to be called before the next solve. An error is thrown if the Cholesky factorization failed.

**Inputs**
- `σ2` - `AbstractMatrix{<:Real}`: output (size of `L U`), overwritten
- `sys` - `DenseSystem` or `SparseSystem`: linear system
- `D` - `AbstractMatrix{<:Real}`: weights of the last solve (size of `L U`)
- `τn` - `Real`: noise precision
- `B` - `Matrix`: workspace

**Outputs**
- `t` - `Real`: `tr(H Σ Hᴴ) = γ / τn`, `γ = tr(H A⁻¹ Hᴴ)` being the effective number of parameters; `σ2` holds `(L Σ Lᴴ)ᵢᵢ`
"""
function posterior_moments!(σ2, sys::NormalSystem, D, τn, B = moment_buffer(sys))
    check_factor(sys.chol[])
    ldiv!(UpperTriangular(sys.A)', load_adjoint!(B, sys.Lt))
    γ = float(size(sys.A, 1))
    for i in eachindex(σ2, D)
        v = sum(abs2, view(B, :, i))
        γ -= D[i] * v
        σ2[i] = v / τn
    end
    return max(γ, zero(γ)) / τn
end

function posterior_moments!(σ2, sys::WoodburySystem, D, τn, B = moment_buffer(sys))
    check_factor(sys.chol[])
    ldiv!(UpperTriangular(sys.A)', copyto!(B, sys.KD))
    γ = zero(eltype(σ2))
    for i in eachindex(σ2, D)
        t = sum(abs2, view(B, :, i))
        γ += D[i] * t
        σ2[i] = max(1 / D[i] - t, 0) / τn
    end
    return γ / τn
end

function posterior_moments!(σ2, sys::SparseSystem, D, τn, B = moment_buffer(sys))
    F = sys.F[]
    check_factor(factorized(F))
    Lt = sys.Lt
    γ = float(size(sys.A, 1))
    for cols in Iterators.partition(axes(Lt, 2), size(B, 2))
        Bc = load_adjoint!(length(cols) == size(B, 2) ? B : B[:, 1:length(cols)], Lt, cols)
        X = F \ Bc
        for (j, i) in enumerate(cols)
            v = max(real(dot(view(Bc, :, j), view(X, :, j))), 0)
            γ -= D[i] * v
            σ2[i] = v / τn
        end
    end
    return max(γ, zero(γ)) / τn
end

"""
    logdet_ratio(sys, logD, logdetL)

`log|A| - Σ log Dᵢ - log|LLᴴ|` for the last solve of `sys`, i.e. `log|I + H (LᴴDL)⁻¹ Hᴴ|` for an invertible `L`.

**Inputs**
- `sys` - `DenseSystem` or `SparseSystem`: linear system
- `logD` - `Real`: sum of the logarithms of the weights of the last solve
- `logdetL` - `Real`: `log|LLᴴ|`

**Outputs**
- `r` - `Real`: log-determinant
"""
logdet_ratio(sys::NormalSystem, logD, logdetL) = cholesky_logdet(sys.A) - logD - logdetL
logdet_ratio(sys::WoodburySystem, logD, logdetL) = cholesky_logdet(sys.A)     # |A| = |LLᴴ| |D| |M|
logdet_ratio(sys::SparseSystem, logD, logdetL) = real(logdet(sys.F[])) - logD - logdetL

cholesky_logdet(A) = 2sum(i -> log(real(A[i, i])), axes(A, 1))

"""
    operator_rank(L, n)

Rank and log-determinant of the smoothing operator of a group.

**Inputs**
- `L` - `UniformScaling` or `AbstractMatrix`: smoothing operator of a term
- `n` - `Integer`: number of rows of the unknown in the group

**Outputs**
- `(; rows, rank, logdet)` - `NamedTuple`: number of rows and rank of `L`, and sum of the logarithms of its non-zero squared singular values (`log|LLᴴ|` when its rows are independent)
"""
operator_rank(L::UniformScaling, n) = (rows = Int(n), rank = iszero(L.λ) ? 0 : Int(n), logdet = iszero(L.λ) ? 0.0 : 2n * log(float(abs(L.λ))))
function operator_rank(L::AbstractMatrix, n)
    m = size(L, 1)
    F = qr(sparse(float.(L)'))                                    # Lᴴ P = Q R
    rank(F) == m && return (rows = m, rank = m, logdet = Float64(2sum(log ∘ abs, diag(F.R))))
    s = svdvals(Matrix(float.(L)))
    s = s[s .> maximum(s; init = 0.0) * maximum(size(L)) * eps()]
    return (rows = m, rank = length(s), logdet = Float64(2sum(log, s; init = 0.0)))
end
