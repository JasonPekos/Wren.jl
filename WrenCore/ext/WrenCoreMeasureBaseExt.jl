module WrenCoreMeasureBaseExt

import MeasureBase as MB
import Plaice
import VarNames
import WrenCore

WrenCore.independent(ms::AbstractArray{<:MB.AbstractMeasure}) = MB.productmeasure(ms)
WrenCore.iid(m::MB.AbstractMeasure, ::Tuple{}) = m
function WrenCore.iid(m::MB.AbstractMeasure, dims::Dims)
    power = MB.powermeasure(m, dims)
    return _iid_layout(power, MB.mspace_elsize(m), dims)
end
_iid_layout(power, _, dims) = power
_iid_layout(power, ::Tuple{}, dims) = power
function _iid_layout(power, base_size::Tuple, dims)
    layout = StackVariates(map(Int, base_size), dims)
    return MB.pushfwd(layout, power, MB.PushfwdRootMeasure(); varsize=size(layout))
end

# MeasureBase represents powers by arrays of marginal variates. Wren's iid
# stacks their coordinates along the leading dimensions of one array.
struct StackVariates{B,D} <: Plaice.AbstractBijector
    base_size::B
    dims::D
end
struct SplitVariates{S} <: Plaice.AbstractBijector
    layout::S
end
Base.size(s::StackVariates) = (s.base_size..., s.dims...)
Plaice.inverse(s::StackVariates) = SplitVariates(s)
Plaice.inverse(s::SplitVariates) = s.layout

function (s::StackVariates)(x::AbstractArray{<:AbstractArray{T}}) where {T}
    size(x) == s.dims || throw(DimensionMismatch("invalid array of marginal draws"))
    return isempty(x) ? similar(x, T, size(s)) : stack(x)
end
function (s::SplitVariates)(x::AbstractArray)
    size(x) == size(s.layout) || throw(DimensionMismatch("invalid stacked draw size"))
    dims = ntuple(i -> length(s.layout.base_size) + i, length(s.layout.dims))
    return eachslice(x; dims)
end
function Plaice.with_logabsdet_jacobian(s::StackVariates, x)
    y = s(x)
    return y, zero(eltype(y))
end
Plaice.with_logabsdet_jacobian(s::SplitVariates, x) = (s(x), zero(eltype(x)))

const IntervalLebesgue = MB.Lebesgue{<:MB.AbstractInterval}
const ScalarMeasure = Union{
    MB.StdMeasure,
    MB.Half,
    MB.Lebesgue{MB.RealValues},
    IntervalLebesgue,
    MB.TruncatedMeasure,
}
Plaice.scalar_to_scalar_bijector(::Union{MB.StdNormal,MB.StdLogistic}) =
    Plaice.TypedIdentity()
Plaice.scalar_to_scalar_bijector(::MB.StdExponential) = Plaice.Log(0, 1)
# The exact Float16 endpoints let wider inputs determine the Jacobian's precision.
Plaice.scalar_to_scalar_bijector(::MB.StdUniform) =
    Plaice.Untruncate(Float16(0), Float16(1))
Plaice.scalar_to_scalar_bijector(::MB.Half{<:Union{MB.StdNormal,MB.StdLogistic}}) =
    Plaice.Log(0, 1)
Plaice.scalar_to_scalar_bijector(::MB.Lebesgue{MB.RealValues}) = Plaice.TypedIdentity()
Plaice.scalar_to_scalar_bijector(m::IntervalLebesgue) =
    Plaice.Untruncate(MB.endpoints(m.support)...)
function Plaice.scalar_to_scalar_bijector(m::MB.TruncatedMeasure)
    return _truncate_chart(Plaice.scalar_to_scalar_bijector(m.parent), m.lo, m.hi)
end
_truncate_chart(::Plaice.TypedIdentity, lo, hi) = Plaice.Untruncate(lo, hi)
_truncate_chart(b::Plaice.Untruncate, lo, hi) =
    Plaice.Untruncate(max(lo, b.lower), min(hi, b.upper))
function _truncate_chart(b::Plaice.Log, lo, hi)
    return b.sign > 0 ? Plaice.Untruncate(max(lo, b.bound), hi) :
           Plaice.Untruncate(lo, min(hi, b.bound))
end

Plaice.from_vec(::ScalarMeasure) = Plaice.OnlyWrap(Plaice.TypedIdentity())
Plaice.to_vec(::ScalarMeasure) = Plaice.VectWrap(Plaice.TypedIdentity())
Plaice.to_unconstrained_vec(m::ScalarMeasure) =
    Plaice.VectWrap(Plaice.scalar_to_scalar_bijector(m))
Plaice.from_unconstrained_vec(m::ScalarMeasure) =
    Plaice.inverse(Plaice.to_unconstrained_vec(m))
Plaice.vec_length(::ScalarMeasure) = 1
Plaice.unconstrained_vec_length(::ScalarMeasure) = 1
Plaice.optic_vec(::ScalarMeasure) = [VarNames.Iden()]
Plaice.unconstrained_optic_vec(::ScalarMeasure) = [VarNames.Iden()]

for f in (
    :from_vec,
    :to_vec,
    :from_unconstrained_vec,
    :to_unconstrained_vec,
    :vec_length,
    :unconstrained_vec_length,
    :optic_vec,
    :unconstrained_optic_vec,
    :scalar_to_scalar_bijector,
)
    @eval Plaice.$f(m::MB.AbstractWeightedMeasure) = Plaice.$f(MB.basemeasure(m))
end

const StackedPower = MB.PushforwardMeasure{<:StackVariates}
const ArrayProduct = MB.ProductMeasure{<:AbstractArray}

_power(m::MB.PowerMeasure) = m
_power(m::StackedPower) = _power(MB.parent(m))
_power(m::MB.AbstractWeightedMeasure) = _power(MB.basemeasure(m))
_base(m) = MB.pwr_base(_power(m))
_dims(m) = map(Int, MB.pwr_size(_power(m)))
_base_size(m) = map(Int, MB.mspace_elsize(_base(m)))
# Copy the mutable parameters individually when Wren isolates an Enzyme model
# argument. The stacking chart and its integer axes are immutable.
WrenCore._dealias(m::StackedPower) = WrenCore.iid(WrenCore._dealias(_base(m)), _dims(m))

# Broadcast scalar charts on the original array so ordered coordinates and
# different finite bounds survive vectorization and device compilation.
struct ScalarLink{B,D} <: Plaice.AbstractBijector
    charts::B
    dims::D
end
struct ScalarInvLink{B,D} <: Plaice.AbstractBijector
    charts::B
    dims::D
end
# Store heterogeneous bounds as numeric columns. Traced arrays and device
# arrays can broadcast these columns directly with the observation array.
struct ScalarChartParameters{F,P}
    parameters::P
end
ScalarChartParameters(f, p) = ScalarChartParameters{f,typeof(p)}(p)
Base.:(==)(a::ScalarChartParameters{F}, b::ScalarChartParameters{F}) where {F} =
    a.parameters == b.parameters
_chartsequal(a, b) = a == b
_chartsequal(a::Ref, b::Ref) = a[] == b[]
for C in (:ScalarLink, :ScalarInvLink)
    @eval Base.:(==)(a::$C, b::$C) = a.dims == b.dims && _chartsequal(a.charts, b.charts)
end
_scalar_chart(bs, dims) = ScalarLink(bs, dims)
_scalar_chart(
    ::Union{Ref{Plaice.TypedIdentity},AbstractArray{Plaice.TypedIdentity}},
    dims,
) = Plaice.Vec(dims)
function _scalar_chart(bs::AbstractArray{<:Plaice.Log}, dims)
    p = (map(b -> b.bound, bs), map(b -> b.sign, bs))
    return ScalarLink(ScalarChartParameters(Plaice.Log, p), dims)
end
function _scalar_chart(bs::AbstractArray{<:Plaice.Untruncate}, dims)
    p = (map(b -> b.lower, bs), map(b -> b.upper, bs))
    return ScalarLink(ScalarChartParameters(Plaice.Untruncate, p), dims)
end
_opposite(::Type{Plaice.Log}) = Plaice.Exp
_opposite(::Type{Plaice.Exp}) = Plaice.Log
_opposite(::Type{Plaice.Untruncate}) = Plaice.Truncate
_opposite(::Type{Plaice.Truncate}) = Plaice.Untruncate
_invert(c::ScalarChartParameters{F}) where {F} =
    ScalarChartParameters(_opposite(F), c.parameters)
_invert(bs) = Plaice.inverse.(bs)
_invert(b::Ref) = Ref(Plaice.inverse(b[]))
Plaice.inverse(b::ScalarLink) = ScalarInvLink(_invert(b.charts), b.dims)
Plaice.inverse(b::ScalarInvLink) = ScalarLink(_invert(b.charts), b.dims)
_apply(b, x) = b(x)
_ladj(b, x) = last(Plaice.with_logabsdet_jacobian(b, x))
_ladj(::Plaice.Exp, y) = y
_map_charts(f, b::Ref, x) = f.(b, x)
_map_charts(f, bs::AbstractArray, x) = map((v, b) -> f(b, v), x, bs)
function _map_charts(f, c::ScalarChartParameters{F}, x) where {F}
    apply(v, p...) = f(F(p...), v)
    return apply.(x, c.parameters...)
end
(b::ScalarLink)(x::AbstractArray) = vec(_map_charts(_apply, b.charts, x))
(b::ScalarInvLink)(y::AbstractVector) = _map_charts(_apply, b.charts, reshape(y, b.dims))
function Plaice.with_logabsdet_jacobian(b::ScalarLink, x::AbstractArray)
    return b(x), sum(_map_charts(_ladj, b.charts, x))
end
function Plaice.with_logabsdet_jacobian(b::ScalarInvLink, y::AbstractVector)
    return b(y), sum(_map_charts(_ladj, b.charts, reshape(y, b.dims)))
end

# Plaice stacks nonempty arrays of multivariate draws. Explicit output
# dimensions also define the zero-draw case, using the same concrete chart.
struct RepeatedVectorChart{B,S} <: Plaice.AbstractBijector
    chart::B
    dims::S
end
Plaice.inverse(t::RepeatedVectorChart) =
    RepeatedVectorChart(Plaice.inverse(t.chart), t.dims)
_empty_result(t::RepeatedVectorChart{<:Plaice.ProductVecTransform}, x) = vec(x)
# A vector view must produce the same dense array type as Plaice's nonempty inverse.
_empty_result(t::RepeatedVectorChart{<:Plaice.ProductVecInvTransform}, y) =
    reshape(copy(y), t.dims)
(t::RepeatedVectorChart)(x) = any(iszero, t.dims) ? _empty_result(t, x) : t.chart(x)
function Plaice.with_logabsdet_jacobian(t::RepeatedVectorChart, x)
    return any(iszero, t.dims) ? (_empty_result(t, x), zero(eltype(x))) :
           Plaice.with_logabsdet_jacobian(t.chart, x)
end

function _flat_power_chart(m, transform)
    base_size, dims = _base_size(m), _dims(m)
    b = transform(_base(m))
    if b isa Plaice.VectWrap
        return _scalar_chart(Ref(b.bijector), dims)
    end
    b isa Plaice.TypedIdentity && return Plaice.Vec((base_size..., dims...))
    chart = Plaice.ProductVecTransform(Plaice.Elementwise(b, dims), nothing, base_size)
    return RepeatedVectorChart(chart, (base_size..., dims...))
end

function _power_chart(m::MB.PowerMeasure, transform)
    chart = _flat_power_chart(m, transform)
    base_size = _base_size(m)
    return isempty(base_size) ? chart : chart ∘ StackVariates(base_size, _dims(m))
end
_power_chart(m::StackedPower, transform) = _flat_power_chart(m, transform)

const Power = Union{MB.PowerMeasure,StackedPower}
Plaice.to_vec(m::Power) = _power_chart(m, Plaice.to_vec)
Plaice.from_vec(m::Power) = Plaice.inverse(Plaice.to_vec(m))
Plaice.to_unconstrained_vec(m::Power) = _power_chart(m, Plaice.to_unconstrained_vec)
Plaice.from_unconstrained_vec(m::Power) = Plaice.inverse(Plaice.to_unconstrained_vec(m))
Plaice.vec_length(m::Power) = prod(_dims(m)) * Plaice.vec_length(_base(m))
Plaice.unconstrained_vec_length(m::Power) =
    prod(_dims(m)) * Plaice.unconstrained_vec_length(_base(m))

_nested_optic(::Nothing, I) = nothing
_nested_optic(o, I) = o ∘ VarNames.Index(Tuple(I), (;))
_stacked_optic(::Nothing, I) = nothing
function _stacked_optic(o, I)
    last = VarNames.olast(o)
    if last isa VarNames.Index
        return VarNames.Index((last.ix..., Tuple(I)...), last.kw) ∘ VarNames.oinit(o)
    end
    return VarNames.Index(Tuple(I), (;)) ∘ o
end
function _power_optics(m, f)
    combine = m isa StackedPower ? _stacked_optic : _nested_optic
    optics = f(_base(m))
    return vec([combine(o, I) for o in optics, I in CartesianIndices(_dims(m))])
end
Plaice.optic_vec(m::Power) = _power_optics(m, Plaice.optic_vec)
Plaice.unconstrained_optic_vec(m::Power) = _power_optics(m, Plaice.unconstrained_optic_vec)

# Array products keep the array of component variates, even when components
# have different sizes or different numbers of unconstrained coordinates.
struct FromProductVector{T,R} <: Plaice.AbstractBijector
    transforms::T
    ranges::R
end
struct ToProductVector{T,R} <: Plaice.AbstractBijector
    transforms::T
    ranges::R
end
for C in (:ToProductVector, :FromProductVector)
    @eval Base.:(==)(a::$C, b::$C) = a.transforms == b.transforms && a.ranges == b.ranges
end
Plaice.inverse(t::FromProductVector) =
    ToProductVector(Plaice.inverse.(t.transforms), t.ranges)
Plaice.inverse(t::ToProductVector) =
    FromProductVector(Plaice.inverse.(t.transforms), t.ranges)

function _range_length_check(ranges, y)
    (isempty(ranges) ? 0 : last(last(ranges))) == length(y) ||
        throw(DimensionMismatch("invalid product vector length"))
    return nothing
end
function (t::FromProductVector)(y::AbstractVector)
    _range_length_check(t.ranges, y)
    return map((b, r) -> b(view(y, r)), t.transforms, t.ranges)
end
function Plaice.with_logabsdet_jacobian(t::FromProductVector, y::AbstractVector)
    _range_length_check(t.ranges, y)
    pairs = map(t.transforms, t.ranges) do b, r
        Plaice.with_logabsdet_jacobian(b, view(y, r))
    end
    return first.(pairs), sum(last, pairs; init=zero(eltype(y)))
end
function (t::ToProductVector)(x::AbstractArray)
    size(x) == size(t.transforms) || throw(DimensionMismatch("invalid product array size"))
    isempty(x) && return similar(x, eltype(eltype(x)), 0)
    return reduce(vcat, vec(map((b, xi) -> b(xi), t.transforms, x)))
end
function Plaice.with_logabsdet_jacobian(t::ToProductVector, x::AbstractArray)
    size(x) == size(t.transforms) || throw(DimensionMismatch("invalid product array size"))
    isempty(x) && return similar(x, eltype(eltype(x)), 0), zero(eltype(eltype(x)))
    pairs = map(Plaice.with_logabsdet_jacobian, t.transforms, x)
    return reduce(vcat, vec(first.(pairs))), sum(last, pairs)
end

function _array_chart(m, transform, coordinate_length)
    ms = MB.marginals(m)
    if MB.mspace_ndims(eltype(ms)) === 0
        transform === Plaice.to_vec && return Plaice.Vec(size(ms))
        return _scalar_chart(Plaice.scalar_to_scalar_bijector.(ms), size(ms))
    end
    lens = coordinate_length.(ms)
    ends = reshape(cumsum(vec(lens)), size(ms))
    ranges = map((stop, len) -> (stop-len+1):stop, ends, lens)
    transforms = transform.(ms)
    return ToProductVector(transforms, ranges)
end
Plaice.to_vec(m::ArrayProduct) = _array_chart(m, Plaice.to_vec, Plaice.vec_length)
Plaice.from_vec(m::ArrayProduct) = Plaice.inverse(Plaice.to_vec(m))
Plaice.to_unconstrained_vec(m::ArrayProduct) =
    _array_chart(m, Plaice.to_unconstrained_vec, Plaice.unconstrained_vec_length)
Plaice.from_unconstrained_vec(m::ArrayProduct) =
    Plaice.inverse(Plaice.to_unconstrained_vec(m))
Plaice.vec_length(m::ArrayProduct) = sum(Plaice.vec_length, MB.marginals(m); init=0)
Plaice.unconstrained_vec_length(m::ArrayProduct) =
    sum(Plaice.unconstrained_vec_length, MB.marginals(m); init=0)
function _array_optics(m, f)
    ms = MB.marginals(m)
    return [_nested_optic(o, I) for I in CartesianIndices(ms) for o in f(ms[I])]
end
Plaice.optic_vec(m::ArrayProduct) = _array_optics(m, Plaice.optic_vec)
Plaice.unconstrained_optic_vec(m::ArrayProduct) =
    _array_optics(m, Plaice.unconstrained_optic_vec)

end # module
