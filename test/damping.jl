# Damping ε of the IR weights: fixed (default) or updated at each iteration
@testset "Damping: default unchanged" begin
    @test IR() === IR(damping = FixedDamping())
    @test MAP() === MAP(damping = FixedDamping())
    @test_throws ArgumentError AdaptiveDamping(floor = 0)
    @test_throws ArgumentError AdaptiveDamping(floor = 1)
    @test_throws TypeError IR(damping = 0.1)

    # fixed rule: reference loop of the IR algorithm, ε being the quantile at the initial solution
    rng = Xoshiro(3)
    for T in (Float64, ComplexF64)
        H, y, λ, q = randn(rng, T, 15, 10), randn(rng, T, 15), 0.5, 0.7
        u = (H'H + λ * I) \ (H'y)
        ε = SourceEstimation.damping(u)
        a = T <: Real ? 1.0 : q / 2
        for _ in 1:20
            u = (H'H + Diagonal(λ * a .* max.(ε, abs.(u)) .^ (q - 2))) \ (H'y)
        end
        s = with_logger(() -> solve(InverseProblem(H, y), Additive(Lq(q); λ); maxiter = 20, tol = 0), NullLogger())
        @test s.u ≈ u rtol = 1e-10
    end
end

@testset "Adaptive damping: rule" begin
    IP = SourceEstimation
    for T in (Float64, ComplexF64)
        rng = Xoshiro(1)
        reg = IP.Regularization(Groups(1:40 => Lq(0.5), 41:60 => Lq(1.0)), 60)
        V = randn(rng, T, 60, 2)
        V[41:60, :] .*= 1e-3
        d = IP.damping_parameters(AdaptiveDamping(floor = 1e-6), reg, V)
        V .*= 2                                                    # ε follows the current iterate, group by group
        ε = copy(@inferred IP.current_damping!(d, reg, V))
        @test ε ≈ [IP.damping(V[1:40, :]), IP.damping(V[41:60, :])]
        # more than 5 % of zero components: relative floor, for any unit
        V[1:10, :] .= 0
        ε = copy(IP.current_damping!(d, reg, V))
        @test ε[1] ≈ 1e-6 * maximum(abs, V[1:40, :])
        @test copy(IP.current_damping!(d, reg, 1e-9 .* V)) ≈ 1e-9 .* ε
        # a group equal to zero keeps its damping
        V[41:60, :] .= 0
        ε2 = IP.current_damping!(d, reg, V)[2]
        @test ε2 ≈ 1e-9 * ε[2]
        # constant damping: returned as is
        e = [0.1, 0.2]
        @test IP.current_damping!(e, reg, V) === e
    end
end

@testset "Adaptive damping: solutions" begin
    quiet(g) = with_logger(g, NullLogger())
    a, b = 1e-6, 1e4              # u → a u, H → b H, hence y → a b y
    rule = AdaptiveDamping()
    for T in (Float64, ComplexF64)
        rng = Xoshiro(5)
        H = beam_frf((ωn5 + ωn6) / 2)
        T <: Real && (H = real(H))
        u = zeros(T, 25)
        u[9] = 1
        y0 = H * u
        y = y0 .+ 0.03norm(y0) / sqrt(length(y0)) .* randn(rng, T, length(y0))
        p1, p2 = InverseProblem(H, y), InverseProblem(b * H, a * b * y)
        G = Groups(1:12 => Lq(0.5), 13:25 => Lq(2.0))
        for (f, alg) in ((Multiplicative(Lq(0.5)), IR(damping = rule)), (Multiplicative(G; multiparameter = true), IR(damping = rule)),
                         (Bayesian(Lq(0.5); q = Fixed()), MAP(damping = rule)), (Bayesian(Lq(1.0)), MAP(damping = rule)))
            s1, s2 = quiet(() -> solve(p1, f, alg)), quiet(() -> solve(p2, f, alg))
            @test argmax(abs.(s1.u)) == 9
            @test norm(s1.u - u) < 0.1
            @test s2.u ≈ a * s1.u rtol = 1e-5
        end
        # convex problem (q = 1, λ fixed): the minimizer of ‖y - Hu‖² + λ s ‖u‖₁ (s = 2 real, 1 complex) is unique. It is reached from any starting point, unlike with the fixed damping, which depends on it
        λ = 0.02 * maximum(abs, H'y)
        from(c, rule) = quiet(() -> solve(p1, Additive(Lq(1.0); λ), IR(damping = rule); init = c * opnorm(H)^2, maxiter = 3000, tol = 1e-10)).u
        u1, u2 = from(1e-5, rule), from(1e1, rule)
        @test u1 ≈ u2 rtol = 1e-3
        @test norm(from(1e-5, FixedDamping()) - from(1e1, FixedDamping())) > 10norm(u1 - u2)
        # optimality: |Hᴴ(y - Hu)| ≤ λ s/2, with equality on the support
        g = abs.(H' * (y - H * u1)) ./ (λ * (T <: Real ? 1 : 1 / 2))
        @test maximum(g) < 1 + 1e-2
        @test g[9] ≈ 1 rtol = 1e-4
    end
    # mixed norm (rows coupled by the weights), and frequency-by-frequency resolution
    ωs = range(0.9, 1.1, length = 6) .* (ωn5 + ωn6) ./ 2
    Hs = [beam_frf(ω) for ω in ωs]
    U = zeros(ComplexF64, 25, 6)
    U[9, :] .= 1
    rng = Xoshiro(6)
    Y = reduce(hcat, [Hs[j] * U[:, j] for j in 1:6])
    Y .+= 0.03norm(Y) / sqrt(length(Y)) .* randn(rng, ComplexF64, size(Y))
    for prior in (Lpq(2, 0.5), Lq(0.5))
        s = quiet(() -> solve(InverseProblem(Hs, Y), Multiplicative(prior), IR(damping = rule)))
        @test norm(s.u - U) / norm(U) < 0.1
    end
end
