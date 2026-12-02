"""
    Uniform(a, b)
    Uniform()

Continuous uniform distribution on the interval `[a, b]` (defaults to `[0.0, 1.0]`).

**Customised batched implementations**: Yes
"""
struct Uniform{A<:Number,B<:Number} <: UnivariateDist
    a::A
    b::B
end

Uniform() = Uniform(0.0, 1.0)

_distribution_measure(d::Uniform) = MB.asmeasure(Dist.Uniform(d.a, d.b; check_args=false))

@inline function DensityInterface.logdensityof(d::Uniform, x::Number)
    # Check the original endpoints before the affine map can round an exterior point to 1.
    base = MB.Lebesgue(MB.Interval(promote(d.a, d.b)...))
    width = d.b - d.a
    return MB.logdensityof(base, x) - log(oftype((x - d.a) / width, width))
end

@inline function _draw_family(rng, ::Type{F}, d::Uniform) where {F}
    return muladd(d.b - d.a, rand(rng, F, MB.StdUniform()), d.a)
end
