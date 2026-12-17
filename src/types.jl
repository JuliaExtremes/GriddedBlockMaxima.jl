
"""
    CurrentStates(μ, ϕ, ξ, κ₁, κ₂, loglike)

Store the current MCMC state of the gridded GEV model.

`μ`, `ϕ`, and `loglike` hold the location, log-scale, and log-likelihood
contribution for each cell. `ξ` is the common shape parameter. `κ₁` and `κ₂`
are the precisions of the location and log-scale fields, respectively.
"""
mutable struct CurrentStates
    μ::Vector{Float64}
    ϕ::Vector{Float64}
    ξ::Float64
    κ₁::Float64
    κ₂::Float64
    loglike::Vector{Float64}

    function CurrentStates(μ, ϕ, ξ, κ₁, κ₂, loglike)
        length(μ) == length(ϕ) == length(loglike) ||
            throw(DimensionMismatch("μ, ϕ, and loglike must have the same length"))
        return new(μ, ϕ, ξ, κ₁, κ₂, loglike)
    end
end

"""
    show(io, state::CurrentStates; prefix=nothing)
    show(io, ::MIME"text/plain", state::CurrentStates; prefix="")

Write a summary of `state` to `io`. Use `text/plain` or pass `prefix`
for a detailed summary with one line per field.
"""
function Base.show(io::IO, state::CurrentStates; prefix=nothing)
    if isnothing(prefix)
        return show(IOContext(io, :compact => true), MIME"text/plain"(), state)
    end
    return show(io, MIME"text/plain"(), state; prefix=prefix)
end

function Base.show(io::IO, ::MIME"text/plain", state::CurrentStates;
                   prefix::AbstractString="")
    print(io, prefix, "CurrentStates (", length(state.μ), " grid cells)")
    get(io, :compact, false) && return nothing

    println(io)
    println(io, prefix, "  location μ = ", state.μ)
    println(io, prefix, "  log-scale ϕ = ", state.ϕ)
    println(io, prefix, "  shape ξ = ", state.ξ)
    println(io, prefix, "  location precision κ₁ = ", state.κ₁)
    println(io, prefix, "  log-scale precision κ₂ = ", state.κ₂)
    print(io, prefix, "  loglike = ", state.loglike)
end

"""
    MHSampler(stepsize_mu, stepsize_phi, stepsize_xi, δ, u)

Store proposal standard deviations and work vectors for the gridded GEV sampler.

`stepsize_mu` and `stepsize_phi` contain one step size per cell, and `stepsize_xi`
controls the proposal for the common shape parameter. All step sizes must be
finite and positive. `δ` and `u` hold standard normal and uniform draws per cell.
"""
mutable struct MHSampler
    stepsize_mu::Vector{Float64}
    stepsize_phi::Vector{Float64}
    stepsize_xi::Float64
    δ::Vector{Float64}
    u::Vector{Float64}

    function MHSampler(stepsize_mu, stepsize_phi, stepsize_xi, δ, u)
        s = new(stepsize_mu, stepsize_phi, stepsize_xi, δ, u)

        n = length(s.stepsize_mu)
        n == length(s.stepsize_phi) == length(s.δ) == length(s.u) ||
            throw(DimensionMismatch("stepsize_mu, stepsize_phi, δ, and u must have the same length"))
        n > 0 || throw(ArgumentError("at least one grid cell is required"))

        valid_step(x) = isfinite(x) && x > 0
        valid = all(valid_step, s.stepsize_mu) &&
                all(valid_step, s.stepsize_phi) &&
                valid_step(s.stepsize_xi)
        valid || throw(ArgumentError("proposal standard deviations must be finite and positive"))

        return s
    end
end

"""
    show(io, sampler::MHSampler; prefix=nothing)
    show(io, ::MIME"text/plain", sampler::MHSampler; prefix="")

Write a summary of `sampler` to `io`. Pass `prefix` to indent the detailed output.
"""
function Base.show(io::IO, sampler::MHSampler; prefix=nothing)
    if isnothing(prefix)
        return Base.show(IOContext(io, :compact => true), MIME"text/plain"(), sampler)
    end
    return Base.show(io, MIME"text/plain"(), sampler; prefix=prefix)
end

function Base.show(io::IO, ::MIME"text/plain", sampler::MHSampler;
                   prefix::AbstractString="")
    print(io, prefix, "MHSampler (", length(sampler.stepsize_mu), " grid cells)")
    get(io, :compact, false) && return nothing

    println(io)
    println(io, prefix, "  stepsize_mu = ", sampler.stepsize_mu)
    println(io, prefix, "  stepsize_phi = ", sampler.stepsize_phi)
    println(io, prefix, "  stepsize_xi = ", sampler.stepsize_xi)
    println(io, prefix, "  δ (standard normal draws) = ", sampler.δ)
    print(io, prefix, "  u (uniform draws) = ", sampler.u)
end

"""
    MCMCChain(draws; niter, warmup=0, iterations=1:niter)

Store MCMC draws as a named tuple with one array per parameter.

Index `k` along the last dimension of each array corresponds to original
iteration `iterations[k]`. `niter` counts all states, including the initial
state, and `warmup` counts the warmup transitions.
"""
struct MCMCChain{D<:NamedTuple,R<:AbstractRange{Int}}
    draws::D
    iterations::R
    niter::Int
    warmup::Int

    function MCMCChain(draws::D; niter::Int, warmup::Int=0,
                       iterations::AbstractRange{Int}=1:niter) where {D<:NamedTuple}
        0 <= warmup < niter || throw(ArgumentError("expected 0 ≤ warmup < niter"))
        !isempty(iterations) && step(iterations) > 0 &&
            1 <= first(iterations) <= last(iterations) <= niter ||
            throw(ArgumentError("iterations must be increasing and within 1:niter"))

        for (name, A) in pairs(draws)
            A isa AbstractArray && ndims(A) > 0 ||
                throw(ArgumentError("$name must have an iteration axis"))
            axes(A, ndims(A)) == axes(iterations, 1) ||
                throw(DimensionMismatch("inconsistent iteration axis for $name"))
        end

        return new{D,typeof(iterations)}(draws, iterations, niter, warmup)
    end
end

function Base.show(io::IO, c::MCMCChain)
    print(io, "MCMCChain(retained states = ", length(c.iterations), "/", c.niter, ")")
end

function Base.show(io::IO, ::MIME"text/plain", c::MCMCChain)
    iters = c.iterations

    println(io, c)
    println(io, "  Warmup transitions       = ", c.warmup)
    println(io, "  Initial states discarded = ", first(iters) - 1)
    println(io, "  Retained iterations      = ", first(iters), " to ", last(iters),
            " (thinning interval = ", step(iters), ")")
    print(io, "  Parameters")

    for (name, draws) in pairs(c.draws)
        print(io, "\n    ", name, "  ", size(draws), "  ", eltype(draws))
    end

    return nothing
end

"""
    subchain(c::MCMCChain; discard=0, thin=1)

Return a subchain starting at stored position `discard + 1` in `c` and keeping
one state every `thin` positions.

The draws are views into the arrays of `c`. The subchain preserves the original
iteration numbers, `niter`, and `warmup`.
"""
function subchain(c::MCMCChain; discard::Int=0, thin::Int=1)
    n = length(c.iterations)
    0 <= discard < n || throw(ArgumentError("discard must be in 0:$(n - 1)"))
    thin >= 1 || throw(ArgumentError("thin must be positive"))

    k = (discard + 1):thin:n
    draws = map(A -> selectdim(A, ndims(A), k), c.draws)

    return MCMCChain(draws; niter=c.niter, warmup=c.warmup,
                     iterations=c.iterations[k])
end

"""
    convert_draw_type(chain::MCMCChain, T::Type{<:AbstractFloat})

Return a chain with dense draw arrays of element type `T` and the original
iteration metadata.
"""
function convert_draw_type(chain::MCMCChain, T::Type{<:AbstractFloat})

    converted_draws = map(A -> convert(Array{T}, A), chain.draws)
    converted_chain = MCMCChain(converted_draws; niter = chain.niter, warmup = chain.warmup, iterations = chain.iterations)

    return converted_chain

end

"""
    GriddedGEVFit(data, F_unit, chain)

Store a fitted spatial GEV model for gridded block maxima.

`data` contains one vector of block maxima per grid cell. `F_unit` defines the
unit-precision iGMRF shared by the location and log-scale fields, and `chain`
is the `MCMCChain` of retained parameter draws.
"""
struct GriddedGEVFit{Y,C<:MCMCChain}
    data::Y
    F_unit::GMRF.iGMRF
    chain::C

    function GriddedGEVFit(data::AbstractArray{<:AbstractVector{<:Real}}, F_unit::GMRF.iGMRF, chain::MCMCChain)

        grid = (F_unit.G.m₁, F_unit.G.m₂)
        m = prod(grid)
        n = length(chain.iterations)

        size(data) in ((m,), grid) ||
            throw(DimensionMismatch("expected one observation vector per cell of grid $grid"))

        for name in (:μ, :σ)
            size(chain.draws[name]) in ((m, n), (grid..., n)) ||
                throw(DimensionMismatch("$name has incompatible dimensions for grid $grid and $n retained draws"))
        end

        for name in (:ξ, :κ₁, :κ₂)
            size(chain.draws[name]) == (n,) ||
                throw(DimensionMismatch("$name must be a vector of $n retained draws"))
        end

        return new{typeof(data),typeof(chain)}(data, F_unit, chain)
    end
end

function Base.show(io::IO, fit::GriddedGEVFit)
    F = fit.F_unit
    print(io, "GriddedGEVFit(", F.G.m₁, " × ", F.G.m₂,
          " grid, iGMRF order ", F.order, ")")
end

function Base.show(io::IO, mime::MIME"text/plain", fit::GriddedGEVFit)
    println(io, fit)
    println(io, "  Data  = ", summary(fit.data))
    print(io, "  Chain = ")
    show(io, mime, fit.chain)
end

"""
    convert_draw_type(fm::GriddedGEVFit, T::Type{<:AbstractFloat})

Return a fit with its MCMC draws stored as dense arrays of element type `T`.
Reuse the data and spatial field, and preserve the chain's iteration metadata.
"""
function convert_draw_type(fm::GriddedGEVFit, T::Type{<:AbstractFloat})

    converted_chain = convert_draw_type(fm.chain, T)

    return GriddedGEVFit(fm.data, fm.F_unit, converted_chain)

end

"""
    conditional_dic(fm::GriddedGEVFit)

Compute the conditional DIC from the retained post-warmup draws.
Return `DIC`, `pD`, the mean deviance `D̄`, the deviance `D̂` at the posterior
means of `(μ, log(σ), ξ)`, and the original iteration numbers `sampling_indices`.
"""
function conditional_dic(fm::GriddedGEVFit)

    chain = fm.chain
    draws = chain.draws
    iterations = chain.iterations

    sampling_indices = (chain.warmup+1):chain.niter
    n = length(sampling_indices)

    y = vec(fm.data)
    μ = Float64.(draws.μ[:, sampling_indices])
    ϕ = log.(Float64.(draws.σ[:, sampling_indices]))
    ξ = Float64.(draws.ξ[sampling_indices])

    μ̄ = dropdims(mean(μ, dims=2), dims=2)
    ϕ̄ = dropdims(mean(ϕ, dims=2), dims=2)
    ξ̄ = mean(ξ)

    D̄ᵢ = Vector{Float64}(undef, length(y))
    D̂ᵢ = Vector{Float64}(undef, length(y))

    @showprogress Threads.@threads for i in eachindex(y)

        sum_loglike = 0.0

        μᵢ = view(μ, i, :)
        ϕᵢ = view(ϕ, i, :)

        for k in eachindex(sampling_indices)
            sum_loglike += gev_loglikelihood(y[i], μᵢ[k], ϕᵢ[k], ξ[k])
        end

        D̄ᵢ[i] = -2 * sum_loglike/n
        D̂ᵢ[i] = -2 * gev_loglikelihood(y[i], μ̄[i], ϕ̄[i], ξ̄)

    end

    D̄ = sum(D̄ᵢ)
    D̂ = sum(D̂ᵢ)
    pD = D̄ - D̂

    return (; DIC = D̄ + pD, pD, D̄, D̂, sampling_indices)

end