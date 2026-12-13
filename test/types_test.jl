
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