# Empirical Bayes: maximization of the marginal likelihood (src/solvers/empirical_bayes.jl, src/utils/moments.jl)
quiet_solve(args...; kw...) = with_logger(() -> solve(args...; kw...), NullLogger())
fixed(prior; kw...) = Bayesian(prior; q = Fixed(), kw...)

# Point force on the beam, real or complex data
function evidence_data(T, rng; ny = 30, nu = 25, noise = 0.03)
    H = beam_frf((ωn5 + ωn6) / 2; ny, nu)
    T <: Real && (H = real(H))
    u = zeros(T, nu)
    u[9] = 1
    y0 = H * u
    σ = noise * norm(y0) / sqrt(ny)
    return H, y0 .+ σ .* randn(rng, T, ny), u, σ
end

@testset "Posterior moments against the dense inverse" begin
    IP = SourceEstimation
    rng = Xoshiro(1)
    n = 8
    operators = (IP.IdentitySmoothing(), IP.MatrixSmoothing(sparse(diff_operator(n, 1)[1:(n - 1), :])),
                 IP.MatrixSmoothing(sparse(randn(rng, n, n) + 4I)), IP.MatrixSmoothing(sparse(randn(rng, ComplexF64, n, n) + 4I)))
    for T in (Float64, ComplexF64), ny in (12, 5), store in (identity, sparse), L in operators, ns in (1, 3)
        L isa IP.MatrixSmoothing && eltype(L.L) <: Complex && T <: Real && continue
        H = randn(rng, T, ny * ns, n * ns)
        Y = ns == 1 ? randn(rng, T, ny) : randn(rng, T, ny, ns)
        c = IP.linear_cache(InverseProblem(store(H), Y))
        sys = IP.linear_system(c, L)
        Lg = L isa IP.IdentitySmoothing ? Matrix{Float64}(I, n * ns, n * ns) : kron(Matrix(I, ns, ns), Matrix(L.L))
        D = reshape(exp.(2 .* randn(rng, size(Lg, 1))), :, ns)
        τn = 2.5
        IP.weighted_solve!(zeros(T, n, ns), sys, D)
        σ2 = similar(D)
        t = @inferred IP.posterior_moments!(σ2, sys, D, τn)
        A = H'H + Lg' * Diagonal(vec(D)) * Lg
        Σ = solve_identity(A) ./ τn
        @test vec(σ2) ≈ real(diag(Lg * Σ * Lg')) rtol = 1e-8
        @test t ≈ real(tr(H * Σ * H')) rtol = 1e-8
        r = IP.logdet_ratio(sys, sum(log, D), real(logdet(Hermitian(Lg * Lg'))))
        @test r ≈ logabsdet(A)[1] - sum(log, D) - logabsdet(Lg * Lg')[1] rtol = 1e-8
    end
    # rank of the operators
    @test IP.operator_rank(I, 5) == (rows = 5, rank = 5, logdet = 0.0)
    @test IP.operator_rank(2.0I, 5).logdet ≈ 5log(4)
    L = Matrix(diff_operator(n, 1))                       # square, singular
    r = IP.operator_rank(L, n)
    @test (r.rows, r.rank) == (n, n - 1)
    @test r.logdet ≈ sum(log, svdvals(L)[1:(n - 1)] .^ 2)
    r = IP.operator_rank(diff_operator(n, 2), n)
    @test r.rank == r.rows == n - 2
    @test r.logdet ≈ logdet(Matrix(diff_operator(n, 2) * diff_operator(n, 2)'))
end

# Criterion computed without the formulas of the package: Σy formed explicitly
function direct_evidence(H, y, τn, γ, L = I)
    K = H * (Matrix(L * Matrix(1.0I, size(H, 2), size(H, 2))) \ Matrix(1.0I, size(H, 2), size(H, 2)))
    Σy = Hermitian(Matrix(I / τn + K * Diagonal(γ) * K'))
    return real(logdet(Σy)) + real(dot(y, Σy \ y))
end

@testset "Evidence: exact for q = 2, bound for q < 2" begin
    IP = SourceEstimation
    rng = Xoshiro(2)
    for T in (Float64, ComplexF64), ny in (30, 15)
        H, y, _, _ = evidence_data(T, rng; ny)
        L = Matrix(1.0I, 25, 25) + diagm(1 => fill(-0.5, 24))
        for (prior, op) in ((Lq(2.0), I), (Lq(2.0; L), L), (Groups(1:12 => Lq(2.0), 13:25 => Lq(2.0)), I))
            s = quiet_solve(InverseProblem(H, y), fixed(prior), EmpiricalBayes())
            G = prior isa Groups ? prior.rows : [1:25]
            γ = [1 / s.hyper.τs[findfirst(rows -> i in rows, G)] for i in 1:25]
            @test s.hyper.evidence ≈ direct_evidence(H, y, s.hyper.τn, γ, op) rtol = 1e-6
            @test s.hyper.evidence < s.hyper.evidence_null
        end
        s = quiet_solve(InverseProblem(H, y), Bayesian(ARD()), EmpiricalBayes())
        @test s.hyper.evidence ≈ direct_evidence(H, y, s.hyper.τn, vec(1 ./ s.hyper.τs)) rtol = 1e-6
        @test s.hyper.evidence_null ≈ direct_evidence(H, y, ny / sum(abs2, y), zeros(25)) rtol = 1e-10
    end
    # q < 2, one unknown: marginal likelihood by numerical integration (real data)
    h, y = [1.0, -0.5, 0.8], [1.1, -0.3, 0.7]
    for q in (0.5, 1.0, 1.5, 2.0)
        s = quiet_solve(InverseProblem(reshape(h, :, 1), y), fixed(Lq(q)), EmpiricalBayes(); R = 0.04I)
        τs = s.hyper.τs[1]
        C = exp(IP.log_normalization(IP.RealField(), q)) * τs^(1 / q)
        x = range(-8, 8, length = 400_001)
        yw, hw = y ./ 0.2, h ./ 0.2                                       # whitened data, τn = 1
        p = step(x) * sum(u -> exp(-sum(abs2, yw - hw * u) / 2) * C * exp(-τs * abs(u)^q / q), x)
        J = -2log(p)
        q == 2 ? (@test s.hyper.evidence ≈ J rtol = 1e-6) : (@test J < s.hyper.evidence < J + 2)
        # value of the bound: Gaussian lower bound of the prior at m = E|u|²
        m = (s.weights.W[1])^(2 / (q - 2))
        q == 2 || (pb = step(x) * sum(u -> exp(-sum(abs2, yw - hw * u) / 2) * C * exp(-τs / q * (q / 2 * m^(q / 2 - 1) * u^2 + (1 - q / 2) * m^(q / 2))), x);
                   @test s.hyper.evidence ≈ -2log(pb) rtol = 1e-6)
    end
    # same constant for the complex circular prior: ∫ p(v) dv = 1
    r = range(0, 60, length = 400_001)
    for q in (0.7, 1.0, 2.0)
        @test step(r) * sum(x -> 2π * x * exp(IP.log_normalization(IP.ComplexField(), q) - x^q), r) ≈ 1 rtol = 1e-3
    end
end

@testset "Evidence: stationary point and monotonicity" begin
    IP = SourceEstimation
    rng = Xoshiro(3)
    for T in (Float64, ComplexF64)
        H, y, _, _ = evidence_data(T, rng)
        prob = InverseProblem(H, y)
        sc = IP.normalization(IP.linear_cache(prob), Estimated())
        b = IP.HYPER_B / IP.misfit_factor(IP.field(T))
        # gradient of J + hyperpriors with respect to the logarithms of the precisions
        G = Groups(1:12 => Lq(2.0), 13:25 => Lq(2.0))
        s = quiet_solve(prob, fixed(G), EmpiricalBayes(); tol = 1e-12, maxiter = 20_000)
        obj(θ) = direct_evidence(H, y, exp(θ[1]), [exp(-θ[i <= 12 ? 2 : 3]) for i in 1:25]) +
                 b * (exp(θ[1]) * sc.y^2 + (exp(θ[2]) + exp(θ[3])) * sc.u^2)
        θ = log.([s.hyper.τn; s.hyper.τs])
        for i in 1:3
            e = zeros(3); e[i] = 1e-4
            @test abs(obj(θ + e) - obj(θ - e)) / 2e-4 < 1e-4
            @test obj(θ + 1e3e) > obj(θ) && obj(θ - 1e3e) > obj(θ)
        end
        # non-increasing criterion, hyperpriors included, for the EM and MM algorithms
        for f in (fixed(Lq(2.0)), fixed(Lq(1.0)), fixed(Lq(0.5)), fixed(Groups(1:12 => Lq(0.5), 13:25 => Lq(2.0; L = diff_operator(13, 1)))), Bayesian(ARD())), init in (1e-6opnorm(H)^2, opnorm(H)^2)
            q = f.prior isa ARD ? 2.0 : nothing
            J = map(1:25) do k
                s = quiet_solve(prob, f, EmpiricalBayes(); init, maxiter = k, tol = 0)
                qs = q === nothing ? s.hyper.q : q
                s.hyper.evidence + b * (s.hyper.τn * sc.y^2 + sum(s.hyper.τs .* sc.u .^ qs))
            end
            @test all(diff(J) .<= 1e-9 .* abs.(J[1:end-1]))
        end
    end
end

@testset "Empirical Bayes: one Gaussian group, λ of the marginal likelihood" begin
    rng = Xoshiro(4)
    # (ny = 20 rather than 15: with few real data, the noise and the source may be indistinguishable, the minimum being then at λ → 0)
    for T in (Float64, ComplexF64), ny in (30, 20)
        H, y, _, _ = evidence_data(T, rng; ny, noise = 0.1)
        s = quiet_solve(InverseProblem(H, y), fixed(Lq(2.0)), EmpiricalBayes(); tol = 1e-12, maxiter = 10_000)
        profile(λ) = (S = Hermitian(Matrix(I + H * H' ./ λ)); ny * log(real(dot(y, S \ y))) + real(logdet(S)))
        λ = s.λ[1]
        @test profile(λ) <= minimum(profile, λ .* exp10.(range(-3, 3, length = 400))) + 1e-8
        @test s.u ≈ (H'H + λ * I) \ (H'y) rtol = 1e-8
    end
end

@testset "Empirical Bayes: starting point, units, strategies" begin
    rng = Xoshiro(5)
    for T in (Float64, ComplexF64)
        H, y, u, σ = evidence_data(T, rng)
        prob, λ0 = InverseProblem(H, y), opnorm(H)^2
        for f in (fixed(Lq(2.0)), fixed(Lq(1.0)), fixed(Groups(1:12 => Lq(1.0), 13:25 => Lq(2.0))))
            ref = quiet_solve(prob, f, EmpiricalBayes(); tol = 1e-10, maxiter = 5000)
            @test ref.converged
            for init in (1e-8λ0, 1e-3λ0, 10λ0, GCV(), quiet_solve(prob, Multiplicative(Lq(2.0))))
                @test quiet_solve(prob, f, EmpiricalBayes(); init, tol = 1e-10, maxiter = 5000).u ≈ ref.u rtol = 1e-5
            end
        end
        # units
        a, b = 1e-6, 1e4
        for f in (fixed(Lq(0.5)), fixed(Lq(2.0; L = diff_operator(25, 1))), Bayesian(ARD())), (R1, R2) in ((nothing, nothing), (σ^2 * I, (a * b * σ)^2 * I))
            s1 = quiet_solve(prob, f, EmpiricalBayes(); R = R1)
            s2 = quiet_solve(InverseProblem(b * H, a * b * y), f, EmpiricalBayes(); R = R2)
            q = f.prior isa ARD ? 2.0 : s1.hyper.q
            @test s2.u ≈ a * s1.u rtol = 1e-4
            @test s2.hyper.τs ≈ s1.hyper.τs ./ a .^ q rtol = 1e-3
            @test s1.λ ≈ s1.hyper.τs ./ s1.hyper.τn
            # J changes like the density of the whitened data (and of u in the null space of L)
            shift = (R1 === nothing ? 2 * 30 * log(a * b) : 0.0) - (isnan(s1.hyper.evidence_null) ? 2log(a) : 0.0)
            @test s2.hyper.evidence ≈ s1.hyper.evidence + shift rtol = 1e-5
            isnan(s1.hyper.evidence_null) || @test s2.hyper.evidence_null - s2.hyper.evidence ≈ s1.hyper.evidence_null - s1.hyper.evidence rtol = 1e-5
        end
        # same result with a sparse operator
        for f in (fixed(Lq(0.5)), fixed(Lq(1.0; L = diff_operator(25, 2))), Bayesian(ARD()))
            s1 = quiet_solve(prob, f, EmpiricalBayes(); init = 1e-2λ0)
            s2 = quiet_solve(InverseProblem(sparse(H), y), f, EmpiricalBayes(); init = 1e-2λ0)
            @test s2.u ≈ s1.u rtol = 1e-5
            @test s2.hyper.evidence ≈ s1.hyper.evidence rtol = 1e-6
        end
        # known hyperparameters, noise covariance, posterior, trace
        s = quiet_solve(prob, fixed(Lq(1.0); τn = 1 / σ^2, τs = 10.0), EmpiricalBayes(); precision = true, trace = true)
        @test s.hyper.τn == 1 / σ^2 && s.hyper.τs ≈ [10.0]
        @test s.hyper.evidence_null ≈ sum(abs2, y) / σ^2 + 30log(σ^2)
        @test posterior_covariance(s) ≈ inv(Matrix(s.precision)) rtol = 1e-6
        @test s.precision ≈ (H'H + Diagonal(vec(s.weights.D))) ./ σ^2 rtol = 1e-8
        @test size(s.trace.λ, 2) == s.iterations
        @test s.trace.τn ≈ fill(1 / σ^2, s.iterations)
        s = quiet_solve(prob, fixed(Lq(1.0)), EmpiricalBayes(); R = σ^2 * I)
        @test s.hyper.τn == 1
        # weights: posterior second moments, without damping
        s = quiet_solve(prob, fixed(Lq(0.5)), EmpiricalBayes(); precision = true)
        m = abs2.(s.u) .+ vec(posterior_std(s)) .^ 2
        @test vec(s.weights.W) ≈ (T <: Real ? 1 : 1 / 4) .* m .^ (-3 / 4) rtol = 1e-4
    end
    # frequency by frequency
    Hs = [beam_frf(ω) for ω in range(0.9, 1.1, length = 4) .* (ωn5 + ωn6) ./ 2]
    Y = reduce(hcat, [Hs[j][:, 9] .* (1 + 0im) for j in 1:4])
    Y .+= 0.02norm(Y) / sqrt(length(Y)) .* randn(rng, ComplexF64, size(Y))
    for f in (fixed(Lq(0.5)), Bayesian(ARD()))
        s = quiet_solve(InverseProblem(Hs, Y), f, EmpiricalBayes())
        for j in 1:4
            sj = quiet_solve(InverseProblem(Hs[j], Y[:, j]), f, EmpiricalBayes())
            @test s.u[:, j] ≈ sj.u
            @test s.hyper.evidence[j] ≈ sj.hyper.evidence
            @test s.hyper.evidence_null[j] ≈ sj.hyper.evidence_null
        end
        @test size(quiet_solve(InverseProblem(Hs, Y), f; init = s).u) == (25, 4)          # start of MAP() and of the element-wise algorithm
    end
end

@testset "Empirical Bayes, then MAP: no collapse" begin
    H, y, u, _ = evidence_data(Float64, Xoshiro(6))
    prob, f = InverseProblem(H, y), fixed(Lq(0.5))
    # too regularized start: degenerate mode u ≈ 0 of the joint posterior
    bad = 1e3opnorm(H)^2
    @test norm(quiet_solve(prob, f, MAP(); init = bad).u) < 1e-3
    s = quiet_solve(prob, f, EmpiricalBayes(); init = bad)
    map = quiet_solve(prob, f, MAP(); init = s)
    @test argmax(abs.(map.u)) == 9
    @test norm(map.u - u) < 0.05
    @test norm(map.u - u) < norm(s.u - u)
end

@testset "Empirical Bayes: errors and warnings" begin
    rng = Xoshiro(7)
    H, y, _, _ = evidence_data(Float64, rng)
    prob = InverseProblem(H, y)
    L = diff_operator(25, 1)                                        # square, rank 24
    Hs, Y = [beam_frf(ω) for ω in (1e3, 2e3)], randn(rng, ComplexF64, 30, 2)
    message(args...) = try solve(args...); "" catch e; e isa ArgumentError ? e.msg : rethrow() end
    @test occursin("q = Fixed()", message(prob, Bayesian(Lq(1.0)), EmpiricalBayes()))
    @test occursin("rank 24 for 25 rows", message(prob, fixed(Lq(1.0; L)), EmpiricalBayes()))
    @test occursin("rank 24 for 25 rows", message(prob, Bayesian(ARD(; L)), EmpiricalBayes()))
    @test occursin("linearly independent", message(InverseProblem(Hs, Y), fixed(Lq(1.0; L)), EmpiricalBayes()))   # before the threaded loop
    @test quiet_solve(prob, fixed(Lq(2.0; L)), EmpiricalBayes()).converged
    @test isnan(quiet_solve(prob, fixed(Lq(2.0; L)), EmpiricalBayes()).hyper.evidence_null)
    @test occursin("requires Lq terms", message(InverseProblem(Hs, Y), fixed(Lpq(2, 1.0)), EmpiricalBayes()))
    for f in (Additive(Lq(1.0); λ = 0.1), Multiplicative(Lq(1.0)))
        @test occursin("IR()", message(prob, f, EmpiricalBayes()))
    end
    # noise only: model without source preferred
    noise = InverseProblem(H, randn(Xoshiro(8), 30))
    @test_logs (:warn, r"explained by noise alone.*conservative") match_mode = :any solve(noise, fixed(Lq(0.5)), EmpiricalBayes())
    @test_logs solve(prob, fixed(Lq(2.0)), EmpiricalBayes())          # no message
    @test_logs (:warn, r"EmpiricalBayes: no convergence") match_mode = :any solve(prob, fixed(Lq(2.0)), EmpiricalBayes(); maxiter = 1)
end
