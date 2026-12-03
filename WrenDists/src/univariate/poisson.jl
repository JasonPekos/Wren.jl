"""
    Poisson{R}(λ)
    Poisson{R}()
    Poisson(λ)
    Poisson()

Poisson distribution with rate `λ` (default 1.0).

The type parameter `R` is the type that `rand()` will return; by default it is equal to
`typeof(λ)`. Note that this can be surprising as `λ` is often a float, but one may expect
`rand` to return integers as the Poisson distribution is discrete! To force `rand` to return
an integer, one can use `Poisson{Int}(λ)`.

The reason why WrenDists defaults to using a float as the return type is that it allows us
to signal a failure when the rate parameter is invalid (e.g. `λ < 0` or `λ = NaN`) by
returning `NaN`. (We could throw an error, but this often leads to performance issues on
GPUs.) With an integer return type, there is no `NaN` value, so we instead return an
arbitrary invalid value (currently `$INVALID_INT_VALUE`) to signal a failure. **If you are
using an integer return type, you should be aware of this behaviour.**

**Customised batched implementations**: Yes
"""
struct Poisson{R<:Number,L<:Number} <: DiscreteUnivariateDist
    λ::L
end

Poisson{R}(λ::Number) where {R} = Poisson{R,typeof(λ)}(λ)
Poisson(λ::Number) = Poisson{float(typeof(λ)),typeof(λ)}(λ)
Poisson{R}() where {R} = Poisson{R}(1.0)
Poisson() = Poisson(1.0)

Base.eltype(::Type{<:Poisson{R}}) where {R} = R

_distribution_measure(d::Poisson) = MB.asmeasure(Dist.Poisson(d.λ; check_args=false))
@inline function _count_support(x)
    k = MB._count_value(x)
    return isfinite(k) & isinteger(k) & (k >= 0)
end
@inline insupport(::Poisson, x::Number) = _count_support(x)

@inline function _poisson_score(x, λ)
    if x isa Real && λ isa Real
        return MB.logdensityof(MB.asmeasure(Poisson(λ)), x)
    end
    valid = _count_support(x) & isfinite(λ) & (λ >= 0)
    ext = Base.get_extension(MB, :MeasureBaseDistributionsExt)
    lp = ext._poisson_logd(ifelse(valid, λ, one(λ)), ifelse(valid, x, zero(x)))
    return ifelse(valid, lp, oftype(lp, -Inf))
end
DensityInterface.logdensityof(d::Poisson, x::Number) = _poisson_score(x, d.λ)

_invalid_poisson(::Type{T}) where {T<:Integer} =
    T(clamp(INVALID_INT_VALUE, typemin(T), typemax(T)))
_invalid_poisson(::Type{BigInt}) = BigInt(INVALID_INT_VALUE)
_invalid_poisson(::Type{T}) where {T} = T(NaN)
_convert_count(::Type{T}, k) where {T} = T(k)
_poisson_draw_as(::Type{T}, k) where {T<:Integer} = _convert_count(T, min(k, typemax(T)))
_poisson_draw_as(::Type{BigInt}, k) = BigInt(k)
_poisson_draw_as(::Type{T}, k) where {T} = _convert_count(T, k)
function _draw_family(rng, ::Type{F}, d::Poisson{R}) where {F,R}
    ctx = MB.GenContext{F}(rng)
    λ = d.λ
    if within_compile()
        # A one-element rate column uses MeasureBase's traced array sampler.
        # Its -1 for an unsupported rate takes Wren's typed failure value.
        ext = Base.get_extension(MB, :MeasureBaseDistributionsExt)
        k = sum(ext._poisson_draw(ctx, fill(λ, 1), ()))
        return ifelse(k < 0, _invalid_poisson(R), _poisson_draw_as(R, max(k, 0)))
    end
    # The underlying sampler produces an Int before Wren converts the result.
    if !(0 <= λ && λ + 20sqrt(λ) + 60 < typemax(Int))
        return _invalid_poisson(R)
    end
    return _poisson_draw_as(R, rand(ctx, MB.asmeasure(d)))
end

# --- Batched Poisson ---

struct BatchedPoisson{R<:Number,L<:AbstractArray} <: DiscreteBatchedUnivariate
    λ::L
end
BatchedPoisson{R}(λ::AbstractArray) where {R} = BatchedPoisson{R,typeof(λ)}(λ)
BatchedPoisson(λ::AbstractArray) = BatchedPoisson{float(eltype(λ)),typeof(λ)}(λ)

Base.size(d::BatchedPoisson) = size(d.λ)
Base.rand(rng::AbstractRNG, d::BatchedPoisson{R}) where {R} =
    rand.(Ref(rng), Poisson{R}.(d.λ))
MB.asmeasure(d::BatchedPoisson{R}) where {R} = _count_product(Poisson{R}, d.λ)
# The host loop avoids an array of scores. Reactant fuses the broadcast and reduction.
function _sum_poisson_scores(f, a, b)
    within_compile() && return sum(f.(a, b))
    T = float(promote_type(eltype(a), eltype(b)))
    s = zero(T)
    for i in eachindex(a, b)
        s += f(a[i], b[i])
    end
    return s
end
DensityInterface.logdensityof(d::BatchedPoisson, x) =
    _sum_poisson_scores(_poisson_score, x, d.λ)
