using LogExpFunctions: log1mexp, log1psq

# The conditioning mass is Fν(μ/σ). Its two incomplete-beta forms put the
# continued fraction on its convergent side. The central form retains the
# signed first-order term at zero when location or scale is differentiated.
function _student_fraction(a, b, x)
    c = one(x)
    d = inv(one(x) - (a + b) * x / (a + 1))
    frac = d
    power = x
    precision = eps(typeof(float(x)))
    integral_shape = abs(b - round(b)) < sqrt(precision)
    for k in 1:64
        r = a + 2k
        even = k * (b-k) * x / ((r-1) * r)
        odd = -(a+k) * (a+b+k) * x / (r * (r+1))
        d = inv(1 + even * d)
        c = 1 + even / c
        frac *= d*c
        d = inv(1 + odd * d)
        c = 1 + odd / c
        step = d*c
        frac *= step
        # The value terminates exactly when b is an integer. Its derivative
        # with respect to b still receives terms from the rest of the fraction.
        power *= x*x
        settled =
            (abs(step - one(step)) <= precision) &
            ((!integral_shape) | (power <= precision))
        settled isa Bool && settled && break
    end
    return frac
end

_student_logbeta(ν) = log(oftype(ν / 2, π)) / 2 + loggamma(ν / 2) - loggamma((ν + 1) / 2)

function Dists._student_logcdf(ν, t, logbeta=_student_logbeta(ν))
    s = sqrt(ν)
    a = abs(t)
    central = a < sqrt(3 * (ν / (ν+2)))
    h = ν / 2
    half = one(h) / 2
    logtwo = log(oftype(h, 2))
    # Integrate the power series of (1+t²/ν)^(-(ν+1)/2) near zero.
    # Its coefficients stay nonzero at integral degrees of freedom.
    series = central & (a < s/2)
    if series isa Bool && series
        square = -t*t/ν
        term = one(square)
        total = term
        for k in 1:64
            term *= (h + k - half) * square / k
            add = term / (2k+1)
            total += add
            abs(add) <= eps(typeof(float(t)))*abs(total) && break
        end
        return log1p((2*t/s)*exp(-logbeta)*total)-logtwo
    end
    if central isa Bool && central
        square = t*t / ν
        central_fraction = _student_fraction(half, h, square/(1+square))
        return log1p(2*t/sqrt(ν+t*t) * exp(-h*log1p(square)-logbeta) * central_fraction) -
               logtwo
    end
    hi = max(a, s)
    r = min(a, s) / hi
    u = r*r
    den = 1 + u
    x = ifelse(a <= s, inv(den), u / den)
    y = ifelse(a <= s, u / den, inv(den))
    logx = ifelse(a <= s, -log1p(u), 2*(log(s)-log(hi))-log1p(u))
    frac = _student_fraction(
        ifelse(central, half, h),
        ifelse(central, h, half),
        ifelse(central, y, x),
    )
    return MB._select(
        central,
        () -> log1p(2 * (t / hi) / sqrt(den) * exp(h*logx - logbeta) * frac) - logtwo,
        () -> begin
            logtail =
                h*logx + log(ifelse(central, one(y), y))/2 - logbeta + log(frac/h) - logtwo
            ifelse(t < 0, logtail, log1mexp(logtail))
        end,
    )
end

struct StudentKernel{P,L,B} <: MB.AbstractMeasure
    parameters::P
    lognorm::L
    logbeta::B
end
MB.mspace_flatsize(::Type{<:StudentKernel}) = ()
MB.mspace_flatsize(::StudentKernel) = ()
MB.mspace_elsize(::StudentKernel) = ()
MB.getdof(::StudentKernel) = 1
MB.massof(::StudentKernel) = 1
MB.basemeasure(::StudentKernel) = MB.Lebesgue()
MB.insupportof(::StudentKernel, x) = isfinite(x)
Plaice.scalar_to_scalar_bijector(::StudentKernel) = Plaice.TypedIdentity()
function MB.logdensityof_impl(m::StudentKernel, x)
    ν, μ, σ = m.parameters
    z = (x-μ)/σ
    s = sqrt(ν)
    return -(ν+1)/2 * _student_log1psq(z, s) - m.lognorm
end
_student_log1psq(z::Union{Float32,Float64}, s::Union{Float32,Float64}) = log1psq(z/s)
function _student_log1psq(z, s)
    lo, hi = _tdist_scales(abs(z), s)
    return log1p(abs2(lo/hi)) + 2*(log(hi)-log(s))
end
MB.logdensity_def(m::StudentKernel, x) = MB.logdensityof_impl(m, x)
function _half_student(ν, μ, σ)
    logbeta = _student_logbeta(ν)
    logmass = Dists._student_logcdf(ν, μ/σ, logbeta)
    parent = StudentKernel((ν, μ, σ), log(σ) + log(ν)/2 + logbeta, logbeta)
    lower = zero(logmass)
    truncation = MB.TruncatedMeasure(parent, lower, oftype(lower, Inf), exp(logmass))
    return _with_sample_type(MB.NormalizedMeasure(truncation, logmass), typeof(logmass))
end

function _student_logtail(m::StudentKernel, x, upper)
    ν, μ, σ = m.parameters
    t = upper ? (μ-x)/σ : (x-μ)/σ
    return Dists._student_logcdf(ν, t, m.logbeta)
end
MB.logsmf(m::StudentKernel, x) = _student_logtail(m, x, false)
MB.logcsmf(m::StudentKernel, x) = _student_logtail(m, x, true)
MB.smf(m::StudentKernel, x) = exp(MB.logsmf(m, x))
MB.csmf(m::StudentKernel, x) = exp(MB.logcsmf(m, x))

# Newton's variable is asinh(t/√ν). The log lower tail is nearly linear
# in these coordinates even in the power-law tail.
function _student_lowquantile(ν, lp, logbeta, z=MB.Φinv(exp(lp)))
    w = min(asinh((z + z*(z*z+1)/(4ν))/sqrt(ν)), zero(z))
    for _ in 1:8
        logf = Dists._student_logcdf(ν, sqrt(ν)*sinh(w), logbeta)
        logcosh = abs(w) + log1p(exp(-2abs(w))) - log(oftype(w, 2))
        step = (logf-lp)*exp(logf+ν*logcosh+logbeta)
        w = min(w-step, zero(w))
        settled = abs(step) <= 4eps(typeof(float(lp))) * max(one(w), abs(w))
        settled isa Bool && settled && break
    end
    return sqrt(ν)*sinh(w)
end
function _student_quantile(ν, p, logbeta)
    q = min(p, 1-p)
    safe = ifelse(q > 0, q, one(q)/2)
    z = _student_lowquantile(ν, log(safe), logbeta)
    lower = ifelse(q == 0, oftype(z, -Inf), z)
    out = ifelse(p <= one(p)/2, lower, -lower)
    return ifelse((p >= 0) & (p <= 1), out, oftype(out, NaN))
end
function MB.invsmf(m::StudentKernel, p)
    ν, μ, σ = m.parameters
    return μ + σ*_student_quantile(ν, p, m.logbeta)
end
function MB.invcsmf(m::StudentKernel, p)
    ν, μ, σ = m.parameters
    return μ - σ*_student_quantile(ν, p, m.logbeta)
end

# A one-sided truncation can have finite log mass below the floating-point
# range. MeasureBase asks for an inverse log tail directly in that case.
function _student_invlog(m::StudentKernel, lp, upper)
    ν, μ, σ = m.parameters
    loghalf = -log(oftype(lp, 2))
    tail = min(lp, log1mexp(min(lp, zero(lp))))
    safe = ifelse(isfinite(tail), tail, loghalf)
    z = _student_lowquantile(ν, safe, m.logbeta, MB.invlogsmf(MB.StdNormal(), safe))
    z = ifelse(tail == -Inf, oftype(z, -Inf), z)
    x = μ + σ * ifelse(upper == (lp <= loghalf), -z, z)
    return ifelse(lp <= 0, x, oftype(x, NaN))
end
MB.invlogsmf(m::StudentKernel, lp) = _student_invlog(m, lp, false)
MB.invlogcsmf(m::StudentKernel, lp) = _student_invlog(m, lp, true)
MB.rand_impl(ctx::MB.GenContext, m::StudentKernel) =
    MB.invsmf(m, rand(ctx, MB.StdUniform()))

const TruncatedStudent = MB.NormalizedMeasure{<:MB.TruncatedMeasure{<:StudentKernel}}
function _bounded_student_quantile(m, p, upper)
    t = MB.basemeasure(m)
    # Returning the bound exactly avoids a round trip through its tail probability.
    return MB._select(
        iszero(p) | isone(p),
        () -> ifelse(iszero(p) == upper, t.hi, t.lo),
        () -> MB._truncated_quantile(t, p, upper),
    )
end
MB.invsmf(m::TruncatedStudent, p) = _bounded_student_quantile(m, p, false)
MB.invcsmf(m::TruncatedStudent, p) = _bounded_student_quantile(m, p, true)

function _draw(rng, ::Type{T}, m::TruncatedStudent) where {T}
    t = MB.basemeasure(m)
    if t.hi == Inf && t.mass >= floatmin(T)
        u = one(T) - rand(rng, T)
        isone(u) && return T(t.lo)
        return max(t.lo, MB.invcsmf(t.parent, u*t.mass))
    end
    return rand(rng, T, m)
end
