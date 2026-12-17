
@testset "CurrentStates" begin
    import GriddedBlockMaxima.CurrentStates

    μ = [10.0, 12.0]
    ϕ = [0.2, 0.3]
    ll = [-2.0, -3.0]
    state = CurrentStates(μ, ϕ, 0.1, 2.0, 3.0, ll)

    @test_throws DimensionMismatch CurrentStates(μ, ϕ[1:1], 0.1, 2.0, 3.0, ll)
    @test_throws DimensionMismatch CurrentStates(μ, ϕ, 0.1, 2.0, 3.0, ll[1:1])

    compact = repr(state)
    @test occursin("2 grid cells", compact) && !occursin('\n', compact)

    state.κ₁ = 4.0
    detail = repr("text/plain", state)
    @test occursin("κ₁ = 4.0", detail)
    @test occursin("loglike", detail)

    indented = sprint(io -> show(io, state; prefix="> "))
    @test split(indented, '\n') == ["> " * line for line in split(detail, '\n')]
end

@testset "MHSampler" begin
    import GriddedBlockMaxima.MHSampler

    μsteps = [0.1, 0.2]
    ϕsteps = [0.3, 0.4]
    δ, u = zeros(2), zeros(2)
    s = MHSampler(μsteps, ϕsteps, 0.05, δ, u)

    @test (s.stepsize_mu, s.stepsize_phi, s.stepsize_xi) == (μsteps, ϕsteps, 0.05)

    s.stepsize_xi = 0.08
    @test repr(s) == "MHSampler (2 grid cells)"
    detail = repr("text/plain", s)
    @test occursin("stepsize_xi = 0.08", detail)

    indented = sprint(io -> show(io, s; prefix="> "))
    @test split(indented, '\n') == ["> " * line for line in split(detail, '\n')]

    @test_throws DimensionMismatch MHSampler(μsteps, ϕsteps, 0.05, δ, zeros(1))
    @test_throws ArgumentError MHSampler(Float64[], Float64[], 0.05, Float64[], Float64[])
    @test_throws ArgumentError MHSampler([0.0, 0.2], ϕsteps, 0.05, δ, u)
    @test_throws ArgumentError MHSampler(μsteps, [0.3, Inf], 0.05, δ, u)
    @test_throws ArgumentError MHSampler(μsteps, ϕsteps, NaN, δ, u)
end

@testset "MCMCChain" begin
    μ = reshape(collect(1.0:26.0), 2, 13)
    ξ = collect(1.0:13.0)
    draws = (; μ, ξ)
    c = MCMCChain(draws; niter=13, warmup=2)

    @testset "constructor" begin
        @test c.draws === draws
        @test c.iterations == 1:13
        @test_throws ArgumentError MCMCChain(draws; niter=13, warmup=13)
        @test_throws ArgumentError MCMCChain(draws; niter=13, iterations=2:14)
        @test_throws DimensionMismatch MCMCChain((; μ, ξ=ξ[1:12]); niter=13)
    end

    trimmed = subchain(c; discard=c.warmup + 1, thin=2)
    post = subchain(trimmed; thin=2)
    expected = 4:4:12

    @testset "subchain" begin
        @test post.iterations == expected
        @test (post.niter, post.warmup) == (13, 2)
        @test post.draws == (μ=μ[:, expected], ξ=ξ[expected])
        @test_throws ArgumentError subchain(post; discard=3)
        @test_throws ArgumentError subchain(c; thin=0)

        # The subchain shares storage with the original draws.
        μ[1, 4] = -1.0
        @test post.draws.μ[1, 1] == -1.0
    end

    @testset "show" begin
        @test repr(post) == "MCMCChain(retained states = 3/13)"

        detail = replace(repr("text/plain", post), r"\s+" => " ")
        @test occursin("Warmup transitions = 2", detail)
        @test occursin("Initial states discarded = 3", detail)
        @test occursin("4 to 12 (thinning interval = 4)", detail)
        @test occursin("μ (2, 3) Float64", detail)
        @test occursin("ξ (3,) Float64", detail)
    end
end

@testset "GriddedGEVFit" begin
    F_unit = GMRF.iGMRF(2, 3; order=1)
    y = [Float32[j, j + 1] for j in 1:6]
    draws = (μ=zeros(6, 3), σ=ones(6, 3), ξ=zeros(3),
             κ₁=ones(3), κ₂=ones(3))
    makechain(d) = MCMCChain(d; niter=8, warmup=2, iterations=4:2:8)

    # One row per grid cell
    chain = makechain(draws)
    fit = GriddedGEVFit(y, F_unit, chain)
    @test fit.data === y
    @test fit.F_unit === F_unit
    @test fit.chain === chain

    # Two spatial dimensions
    y_grid = reshape(y, 2, 3)
    grid_draws = merge(draws, (μ=reshape(draws.μ, 2, 3, 3),
                               ϕ=reshape(draws.σ, 2, 3, 3)))
    grid_chain = makechain(grid_draws)
    grid_fit = GriddedGEVFit(y_grid, F_unit, grid_chain)
    @test grid_fit.data === y_grid
    @test grid_fit.chain === grid_chain

    # Invalid precision or dimensions
    F2 = GMRF.set_precision(F_unit, 2.0)
    bad_field = makechain(merge(draws, (; σ=ones(3, 2, 3))))
    bad_scalar = makechain(merge(draws, (; ξ=zeros(1, 3))))

    @test_throws DimensionMismatch GriddedGEVFit(reshape(y, 3, 2), F_unit, chain)
    @test_throws DimensionMismatch GriddedGEVFit(y, F_unit, bad_field)
    @test_throws DimensionMismatch GriddedGEVFit(y, F_unit, bad_scalar)

    # Compact and detailed display
    @test repr(fit) == "GriddedGEVFit(2 × 3 grid, iGMRF order 1)"
    detail = repr("text/plain", fit)
    @test occursin(summary(y), detail)
    @test occursin(repr("text/plain", chain), detail)
end

@testset "conditional_dic" begin
    import GriddedBlockMaxima: conditional_dic
    y = [[0.0] for _ in 1:4]
    a = log(2.0)
    μ = repeat([0.0 -a a -a a], 4, 1)
    draws = (; μ, σ=ones(4, 5), ξ=zeros(5), κ₁=ones(5), κ₂=ones(5))
    chain = MCMCChain(draws; niter=5, warmup=1)
    fit = GriddedGEVFit(y, iGMRF(2, 2), chain)

    d = conditional_dic(fit)
    @test d.sampling_indices == 2:5
    @test [d.D̄, d.D̂, d.pD, d.DIC] ≈ [10, 8, 2, 12]
end

@testset "convert_draw_type" begin
    import GriddedBlockMaxima.convert_draw_type

    draws = (μ=fill(0.1, 4, 2), σ=ones(4, 2), ξ=zeros(2),
             κ₁=ones(2), κ₂=ones(2))
    chain = MCMCChain(draws; niter=4, warmup=1, iterations=2:2:4)
    fm = GriddedGEVFit([[0.0] for _ in 1:4], iGMRF(2, 2), chain)

    chain32 = convert_draw_type(chain, Float32)
    fm32 = convert_draw_type(fm, Float32)

    @testset "chain conversion" begin
        @test all(A -> eltype(A) === Float32, chain32.draws)
        @test chain32.draws == map(A -> Float32.(A), draws)
        @test (chain32.niter, chain32.warmup, chain32.iterations) == (4, 1, 2:2:4)
    end

    @testset "GriddedGEVFit conversion" begin
        @test all(A -> eltype(A) === Float32, fm32.chain.draws)
        @test fm32.chain.draws == chain32.draws
        @test fm32.data === fm.data
        @test fm32.F_unit === fm.F_unit
    end
end