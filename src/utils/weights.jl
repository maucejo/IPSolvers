# IR weights: penalty values, damping parameter and reweighting (reweight!) -----------------

# `penalty(term, V)` is evaluated on V = L_g U_g.

"""
    penalty(term, V)

Value of a regularization term.

**Inputs**
- `term` - `Lq` or `Lpq`: regularization term
- `V` - `AbstractArray`: argument `L U` of the term

**Outputs**
- `p` - `Real`: `‖V‖_q^q` or `‖V‖_{p,q}^q`
"""
penalty(t::Lq, V) = sum(x -> abs(x)^t.q, V)

# Matrix layout (space × samples) of L u for a mixed norm: as is for a matrix unknown,
# reshaped column-major for a vectorized problem (`samples` columns)
mixed_layout(::Lpq{<:Any,<:Any,Nothing}, V) =
    size(V, 2) > 1 ? V :
    throw(ArgumentError("mixed norm on a single column: for a vectorized problem, give the number of samples (`Lpq(p, q; samples = ns)`)"))
function mixed_layout(t::Lpq{<:Any,<:Any,Int}, V)
    size(V, 2) == t.samples && return V
    size(V, 2) == 1 ||
        throw(DimensionMismatch("L u has $(size(V, 2)) columns, expected 1 (vectorized problem) or $(t.samples)"))
    return reshape(V, :, t.samples)
end

function penalty(t::Lpq, V::AbstractMatrix)
    p, q = t.p, t.q
    return sum(eachrow(mixed_layout(t, V))) do row
        sum(x -> abs(x)^p, row)^(q / p)
    end
end

"""
    penalty(R, V)

Total regularization `Σ_g R_g(V[rows_g, :])`.

**Inputs**
- `R` - `Regularization`: assembled regularization
- `V` - `AbstractMatrix`: argument `L U` of the regularization

**Outputs**
- `p` - `Real`: sum of the group penalties
"""
penalty(R::Regularization, V) =
    sum(penalty(R.terms[g], view(V, R.rows[g], :)) for g in eachindex(R.terms))

"""
    damping(V, level = 0.05)

Damping parameter `ε` avoiding infinite IR weights: a fraction `level` of the values of `|V|` are less than or equal to `ε` (cumulative histogram rule used throughout the papers).

**Inputs**
- `V` - `AbstractArray`: argument `L U` of the regularization term (initial solution)
- `level` - `Real`: fraction of the values below `ε`

**Outputs**
- `ε` - `Real`: damping parameter (`eps()` if the quantile is zero)
"""
function damping(V, level = 0.05)
    a = vec(abs.(V))
    ε = quantile(a, level)
    return ε > 0 ? ε : eps(eltype(a))
end

dampings(R::Regularization, V) = [damping(view(V, rows, :)) for rows in R.rows]

"""
Damping parameters of the groups updated at each iteration ([`AdaptiveDamping`](@ref)).

**Fields**
- `ε` - `Vector{<:Real}`: current damping parameter of each group
- `floor` - `Float64`: lower bound of `ε_g / max|L_g u_g|`
- `a` - `Vector{<:Real}`: buffer of `|L_g u_g|` (size of the largest group)
"""
struct UpdatedDamping{T<:Real}
    ε::Vector{T}
    floor::Float64
    a::Vector{T}
end

"""
    damping_parameters(rule, R, V)

Damping parameters of the groups at the initial solution, in the form used by [`reweighting`](@ref) (dispatch on the rule).

**Inputs**
- `rule` - `FixedDamping` or `AdaptiveDamping`: damping rule
- `R` - `Regularization`: assembled regularization
- `V` - `AbstractMatrix`: argument `L U` of the regularization at the initial solution

**Outputs**
- `ε` - `Vector{<:Real}` (constant) or `UpdatedDamping` (updated at each iteration)
"""
damping_parameters(::FixedDamping, R::Regularization, V) = dampings(R, V)
function damping_parameters(rule::AdaptiveDamping, R::Regularization, V)
    T = real(eltype(V))
    return UpdatedDamping{T}(dampings(R, V), rule.floor, Vector{T}(undef, maximum(length, R.rows) * size(V, 2)))
end

# Damping of the current iteration, V = L U: constant, or computed again for each group with the same quantile as `damping`. A group equal to zero keeps its previous damping.
current_damping!(ε::AbstractVector, R::Regularization, V) = ε
function current_damping!(d::UpdatedDamping, R::Regularization, V)
    for (g, rows) in enumerate(R.rows)
        v = view(V, rows, :)
        a = view(d.a, 1:length(v))
        a .= abs.(vec(v))
        amax = maximum(a)
        amax > 0 && (d.ε[g] = max(quantile!(a, 0.05), d.floor * amax))
    end
    return d.ε
end

# Weights -------------------------------------------------------------------------------
#
# `reweight!(W, term, V, ε)` fills W (same size as V = L_g U_g) with the weights given by the first-order optimality condition, ∂(s R)/∂v̄ = W ⊙ v, and returns s R(V). The scale s depends on the field of the data (2/q real, 1 complex, see `penalty_scale` in `bayes.jl`): W = |v|^(q-2) for real data, (q/2)|v|^(q-2) for complex data.
function reweight!(W, t::Lq, V, ε)
    q, F = t.q, field(eltype(V))
    a = weight_scale(F, q)
    @. W = a * max(ε, abs(V))^(q - 2)
    return penalty_scale(F, q) * penalty(t, V)
end

# W is filled in place: `W` is a view on the rows of the group (see the method on `Regularization`), and `Wm` is that view or, for a vectorized problem, a reshaped view of it (no copy). `@.` turns the assignment into `Wm[i, :] .= …`, which writes into `W`. Weights of the first-order optimality condition, ∂(s R)/∂v̄ᵢⱼ = Wᵢⱼ vᵢⱼ with R = Σᵢ Sᵢ^(q/p), Sᵢ = Σⱼ |vᵢⱼ|^p:  Wᵢⱼ = (s q/2) max(ε^p, Sᵢ)^(q/p − 1) · max(ε, |vᵢⱼ|)^(p − 2).
function reweight!(W, t::Lpq, V, ε)
    p, q, F = t.p, t.q, field(eltype(V))
    a = weight_scale(F, q)
    Vm, Wm = mixed_layout(t, V), mixed_layout(t, W)
    for i in axes(Vm, 1)
        row = view(Vm, i, :)
        ws = a * max(ε^p, sum(x -> abs(x)^p, row))^(q / p - 1)   # weight of row i
        @. Wm[i, :] = ws * max(ε, abs(row))^(p - 2)                     # × element weights
    end
    return penalty_scale(F, q) * penalty(t, V) # W has been filled in place
end

# Fills W (size of L U) group by group, through views on the rows of each group, and the scaled group penalties P = s_g R_g. The returned (W, P) are the arrays given as input.
function reweight!(W, P, R::Regularization, V, ε)
    for g in eachindex(R.terms)
        rows = R.rows[g]
        P[g] = reweight!(view(W, rows, :), R.terms[g], view(V, rows, :), ε[g])
    end
    return W, P
end
