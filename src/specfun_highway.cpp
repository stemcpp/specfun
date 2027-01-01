// Highway dynamic-dispatch & multi-threaded batch special functions for stem::specfun.
// SLEEF xerf_u1 double-double kernel (BSL-1.0, transcribed to Google Highway).

#include "stem/specfun.h"
#include "keel/math.h"

#if defined(STEM_SPECFUN_WITH_THREADS)
#include "keel/thread_pool.h"
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "specfun_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>
#include <hwy/contrib/math/math-inl.h>

HWY_BEFORE_NAMESPACE();
namespace stem::specfun {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

using keel::as;
using keel::f32;
using keel::f64;
using keel::i32;
using keel::i64;
using keel::usize;

template <class V>
struct DD {
    V x;
    V y;
};

template <class V>
HWY_INLINE DD<V> dd_add_v_dd(V x, DD<V> y) noexcept {
    V s = hn::Add(x, y.x);
    V e = hn::Add(hn::Add(hn::Sub(x, s), y.x), y.y);
    return DD<V>{s, e};
}

template <class V>
HWY_INLINE DD<V> dd_add_dd_dd(DD<V> x, DD<V> y) noexcept {
    V s = hn::Add(x.x, y.x);
    V e = hn::Add(hn::Add(hn::Add(hn::Sub(x.x, s), y.x), x.y), y.y);
    return DD<V>{s, e};
}

template <class V>
HWY_INLINE DD<V> dd_add2_dd_v(DD<V> x, V y) noexcept {
    V s = hn::Add(x.x, y);
    V v = hn::Sub(s, x.x);
    V w = hn::Add(hn::Sub(x.x, hn::Sub(s, v)), hn::Sub(y, v));
    return DD<V>{s, hn::Add(w, x.y)};
}

template <class V>
HWY_INLINE DD<V> dd_mul_dd_v(DD<V> x, V y) noexcept {
    V s = hn::Mul(x.x, y);
    V e = hn::MulAdd(x.y, y, hn::MulSub(x.x, y, s));
    return DD<V>{s, e};
}

template <class V>
HWY_INLINE DD<V> dd_squ(DD<V> x) noexcept {
    V s = hn::Mul(x.x, x.x);
    V e = hn::MulAdd(hn::Add(x.x, x.x), x.y, hn::MulSub(x.x, x.x, s));
    return DD<V>{s, e};
}

template <class D, class V>
HWY_INLINE DD<V> dd_rec(D d, DD<V> a) noexcept {
    V one = hn::Set(d, 1.0);
    V s = hn::Div(one, a.x);
    V e = hn::Mul(s, hn::NegMulAdd(a.y, s, hn::NegMulAdd(a.x, s, one)));
    return DD<V>{s, e};
}

template <class V>
HWY_INLINE DD<V> dd_mla_v(V x, DD<V> y, DD<V> z) noexcept {
    return dd_add_dd_dd(z, dd_mul_dd_v(y, x));
}

template <class D, class V>
HWY_INLINE DD<V> poly2dd(D d, V x, V c1, DD<V> c0) noexcept {
    return dd_mla_v(x, DD<V>{c1, hn::Zero(d)}, c0);
}

template <class V>
HWY_INLINE DD<V> poly2dd_b(V x, DD<V> c1, DD<V> c0) noexcept {
    return dd_mla_v(x, c1, c0);
}

template <class D, class V>
HWY_INLINE DD<V> poly4dd(D d, V x, V c3, DD<V> c2, DD<V> c1, DD<V> c0) noexcept {
    return dd_mla_v(hn::Mul(x, x), poly2dd(d, x, c3, c2), poly2dd_b(x, c1, c0));
}

template <class V> HWY_INLINE V P2(V x, V c1, V c0) noexcept { return hn::MulAdd(x, c1, c0); }
template <class V> HWY_INLINE V P4(V x, V x2, V c3, V c2, V c1, V c0) noexcept {
    return hn::MulAdd(x2, hn::MulAdd(x, c3, c2), hn::MulAdd(x, c1, c0));
}
template <class V> HWY_INLINE V P5(V x, V x2, V x4, V c4, V c3, V c2, V c1, V c0) noexcept {
    return hn::MulAdd(x4, c4, P4(x, x2, c3, c2, c1, c0));
}

template <class V>
HWY_INLINE V P8Correct(V x, V x2, V x4, V c7, V c6, V c5, V c4, V c3, V c2, V c1, V c0) noexcept {
    return hn::MulAdd(x4, P4(x, x2, c7, c6, c5, c4), P4(x, x2, c3, c2, c1, c0));
}

template <class V>
HWY_INLINE V P16(V x, V x2, V x4, V x8,
                 V cf, V ce, V cd, V cc, V cb, V ca, V c9, V c8,
                 V c7, V c6, V c5, V c4, V c3, V c2, V c1, V c0) noexcept {
    return hn::MulAdd(x8, P8Correct(x, x2, x4, cf, ce, cd, cc, cb, ca, c9, c8),
                          P8Correct(x, x2, x4, c7, c6, c5, c4, c3, c2, c1, c0));
}

template <class V>
HWY_INLINE V P10(V x, V x2, V x4, V x8,
                 V c9, V c8, V c7, V c6, V c5, V c4, V c3, V c2, V c1, V c0) noexcept {
    return hn::MulAdd(x8, P2(x, c9, c8), P8Correct(x, x2, x4, c7, c6, c5, c4, c3, c2, c1, c0));
}

template <class V>
HWY_INLINE DD<V> dd_normalize(DD<V> t) noexcept {
    V s = hn::Add(t.x, t.y);
    return DD<V>{s, hn::Add(hn::Sub(t.x, s), t.y)};
}

template <class D, class V>
HWY_INLINE V ldexpk(D d, V u, V qd) noexcept {
    const hn::RebindToSigned<D> di;
    auto qi = hn::ConvertTo(di, qd);
    auto bits = hn::ShiftLeft<52>(hn::Add(qi, hn::Set(di, i64(1023))));
    return hn::Mul(u, hn::BitCast(d, bits));
}

template <class D, class V>
HWY_INLINE V expk(D d, DD<V> a) noexcept {
    constexpr f64 R_LN2 = 1.442695040888963407359924681001892137426645954152985934135449406931;
    constexpr f64 L2U   = 0.69314718055966295651160180568695068359375;
    constexpr f64 L2L   = 0.28235290563031577122588448175013436025525412068e-12;

    V u  = hn::Mul(hn::Add(a.x, a.y), hn::Set(d, R_LN2));
    V dq = hn::Round(u);

    DD<V> s = dd_add2_dd_v(a, hn::Mul(dq, hn::Set(d, -L2U)));
    s = dd_add2_dd_v(s, hn::Mul(dq, hn::Set(d, -L2L)));
    s = dd_normalize(s);

    V s2 = hn::Mul(s.x, s.x), s4 = hn::Mul(s2, s2), s8 = hn::Mul(s4, s4);
    u = P10(s.x, s2, s4, s8,
            hn::Set(d, 2.51069683420950419527139e-08),
            hn::Set(d, 2.76286166770270649116855e-07),
            hn::Set(d, 2.75572496725023574143864e-06),
            hn::Set(d, 2.48014973989819794114153e-05),
            hn::Set(d, 0.000198412698809069797676111),
            hn::Set(d, 0.0013888888939977128960529),
            hn::Set(d, 0.00833333333332371417601081),
            hn::Set(d, 0.0416666666665409524128449),
            hn::Set(d, 0.166666666666666740681535),
            hn::Set(d, 0.500000000000000999200722));

    DD<V> t = dd_add_v_dd(hn::Set(d, 1.0), s);
    t = dd_add_dd_dd(t, dd_mul_dd_v(dd_squ(s), u));

    u = hn::Add(t.x, t.y);
    u = ldexpk(d, u, dq);
    u = hn::IfThenZeroElse(hn::Lt(a.x, hn::Set(d, -1000.0)), u);
    return u;
}

// Evaluates erfc(|a|) as a double-double pair for |a| <= 6.
template <class D, class V>
HWY_INLINE DD<V> ErfcAbsDD(D d, V absx) noexcept {
    static constexpr f64 A_lo[21] = {
        -0.2083271002525222097e-14, +0.7151909970790897009e-13, -0.1162238220110999364e-11,
        +0.1186474230821585259e-10, -0.8499973178354613440e-10, +0.4507647462598841629e-9,
        -0.1808044474288848915e-8,  +0.5435081826716212389e-8,  -0.1143939895758628484e-7,
        +0.1215442362680889243e-7,  +0.1669878756181250355e-7,  -0.9808074602255194288e-7,
        +0.1389000557865837204e-6,  +0.2945514529987331866e-6,  -0.1842918273003998283e-5,
        +0.3417987836115362136e-5,  +0.3860236356493129101e-5,  -0.3309403072749947546e-4,
        +0.1060862922597579532e-3,  +0.2323253155213076174e-3,  +0.1490149719145544729e-3};
    static constexpr f64 A_hi[21] = {
        -0.4024015130752621932e-18, +0.3847193332817048172e-16, -0.1749316241455644088e-14,
        +0.5029618322872872715e-13, -0.1025221466851463164e-11, +0.1573695559331945583e-10,
        -0.1884658558040203709e-9,  +0.1798167853032159309e-8,  -0.1380745342355033142e-7,
        +0.8525705726469103499e-7,  -0.4160448058101303405e-6,  +0.1517272660008588485e-5,
        -0.3341634127317201697e-5,  -0.2515023395879724513e-5,  +0.6539731269664907554e-4,
        -0.3551065097428388658e-3,  +0.1210736097958368864e-2,  -0.2605566912579998680e-2,
        +0.1252823202436093193e-2,  +0.1820191395263313222e-1,  -0.1021557155453465954e+0};

    const V one = hn::Set(d, 1.0);
    V x  = hn::Min(absx, hn::Set(d, 6.0));
    V x2 = hn::Mul(x, x), x4 = hn::Mul(x2, x2);
    V x8 = hn::Mul(x4, x4), x16 = hn::Mul(x8, x8);

    auto o25 = hn::Le(x, hn::Set(d, 2.5));
    V c[21];
    for (i32 k = 0; k < 21; ++k) {
        c[k] = hn::IfThenElse(o25, hn::Set(d, A_lo[k]), hn::Set(d, A_hi[k]));
    }

    V t = hn::MulAdd(x16, P5(x, x2, x4, c[0], c[1], c[2], c[3], c[4]),
                          P16(x, x2, x4, x8,
                              c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12],
                              c[13], c[14], c[15], c[16], c[17], c[18], c[19], c[20]));

    DD<V> dc2 = DD<V>{hn::IfThenElse(o25, hn::Set(d, 0.0092877958392275604405), hn::Set(d, -0.63691044383641748361)),
                      hn::IfThenElse(o25, hn::Set(d, 7.9287559463961107493e-19), hn::Set(d, -2.4249477526539431839e-17))};
    DD<V> dc1 = DD<V>{hn::IfThenElse(o25, hn::Set(d, 0.042275531758784692937), hn::Set(d, -1.1282926061803961737)),
                      hn::IfThenElse(o25, hn::Set(d, 1.3785226620501016138e-19), hn::Set(d, -6.2970338860410996505e-17))};
    DD<V> dc0 = DD<V>{hn::IfThenElse(o25, hn::Set(d, 0.07052369794346953491), hn::Set(d, -1.2261313785184804967e-05)),
                      hn::IfThenElse(o25, hn::Set(d, 9.5846628070792092842e-19), hn::Set(d, -5.5329707514490107044e-22))};

    DD<V> tp = poly4dd(d, x, t, dc2, dc1, dc0);
    DD<V> s2 = dd_add_v_dd(one, dd_mul_dd_v(tp, x));
    s2 = dd_squ(s2);
    s2 = dd_squ(s2);
    s2 = dd_squ(s2);
    s2 = dd_squ(s2);
    s2 = dd_rec(d, s2);
    return DD<V>{hn::IfThenElse(o25, s2.x, expk(d, tp)),
                 hn::IfThenElse(o25, s2.y, hn::Zero(d))};
}

void ErfLoopF64(const f64* in, f64* out, usize n) {
    const hn::ScalableTag<f64> d;
    const usize lanes = hn::Lanes(d);
    using V = hn::VFromD<decltype(d)>;
    const V one    = hn::Set(d, 1.0);
    const V negOne = hn::Set(d, -1.0);
    const V c2spi  = hn::Set(d, 1.12837916709551262756245475959);

    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        V a    = hn::LoadU(d, in + i);
        V absx = hn::Abs(a);
        DD<V> t2 = ErfcAbsDD(d, absx);
        t2 = dd_add2_dd_v(t2, negOne);
        V z = hn::Neg(hn::Add(t2.x, t2.y));
        z = hn::IfThenElse(hn::Lt(absx, hn::Set(d, 1e-8)), hn::Mul(absx, c2spi), z);
        z = hn::IfThenElse(hn::Ge(absx, hn::Set(d, 6.0)), one, z);
        z = hn::IfThenElse(hn::IsInf(a), one, z);
        z = hn::IfThenElse(hn::Eq(a, hn::Zero(d)), hn::Zero(d), z);
        z = hn::CopySign(z, a);
        z = hn::IfThenElse(hn::IsNaN(a), a, z);
        hn::StoreU(z, d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = stem::specfun::erf(in[i]);
    }
}

void ErfcLoopF64(const f64* in, f64* out, usize n) {
    const hn::ScalableTag<f64> d;
    const usize lanes = hn::Lanes(d);
    using V = hn::VFromD<decltype(d)>;
    const V two = hn::Set(d, 2.0);
    const V hi_lim = hn::Set(d, 5.5);

    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        V a = hn::LoadU(d, in + i);
        // For x <= 5.5 and finite, ErfcAbsDD gives full-precision erfc(|x|) (and x < -6 saturates to 2.0).
        if (HWY_LIKELY(hn::AllTrue(d, hn::And(hn::Le(a, hi_lim), hn::IsFinite(a))))) {
            V absx = hn::Abs(a);
            DD<V> erfc_abs = ErfcAbsDD(d, absx);
            V pos_res = hn::Add(erfc_abs.x, erfc_abs.y);
            DD<V> neg_dd = dd_add_v_dd(two, DD<V>{hn::Neg(erfc_abs.x), hn::Neg(erfc_abs.y)});
            V neg_res = hn::Add(neg_dd.x, neg_dd.y);
            neg_res = hn::IfThenElse(hn::Le(a, hn::Set(d, -6.0)), two, neg_res);
            V res = hn::IfThenElse(hn::Lt(a, hn::Zero(d)), neg_res, pos_res);
            res = hn::IfThenElse(hn::Eq(a, hn::Zero(d)), hn::Set(d, 1.0), res);
            hn::StoreU(res, d, out + i);
        } else {
            for (usize j = 0; j < lanes; ++j) {
                out[i + j] = stem::specfun::erfc(in[i + j]);
            }
        }
    }
    for (; i < n; ++i) {
        out[i] = stem::specfun::erfc(in[i]);
    }
}

// Chebyshev rational-exponential erfc(|x|) over [0, +inf) in f32 (~1e-7 relative error across [0, 10.2]).
template <class D, class V>
HWY_INLINE V ErfcAbsF32(D d, V absx) noexcept {
    const V x = hn::Min(absx, hn::Set(d, 10.5f));
    const V one = hn::Set(d, 1.0f);
    const V t = hn::Div(one, hn::MulAdd(hn::Set(d, 0.5f), x, one));

    V p = hn::Set(d, 0.17087277f);
    p = hn::MulAdd(p, t, hn::Set(d, -0.82215223f));
    p = hn::MulAdd(p, t, hn::Set(d,  1.48851587f));
    p = hn::MulAdd(p, t, hn::Set(d, -1.13520398f));
    p = hn::MulAdd(p, t, hn::Set(d,  0.27886807f));
    p = hn::MulAdd(p, t, hn::Set(d, -0.18628806f));
    p = hn::MulAdd(p, t, hn::Set(d,  0.09678418f));
    p = hn::MulAdd(p, t, hn::Set(d,  0.37409196f));
    p = hn::MulAdd(p, t, hn::Set(d,  1.00002368f));
    p = hn::MulAdd(p, t, hn::Set(d, -1.26551223f));

    // Split x = xh + xl (12 high mantissa bits) so -x^2 is exact before Exp
    const hn::RebindToUnsigned<D> du;
    const V xh = hn::BitCast(d, hn::And(hn::BitCast(du, x), hn::Set(du, 0xFFFFF000u)));
    const V xl = hn::Sub(x, xh);
    const V e_hi = hn::Exp(d, hn::Neg(hn::Mul(xh, xh)));
    const V e_lo = hn::Exp(d, hn::NegMulAdd(xl, hn::Add(xh, x), p));
    const V r = hn::Mul(t, hn::Mul(e_hi, e_lo));
    return hn::IfThenZeroElse(hn::Gt(absx, hn::Set(d, 10.2f)), r);
}

void ErfLoopF32(const f32* in, f32* out, usize n) {
    const hn::ScalableTag<f32> d;
    const usize lanes = hn::Lanes(d);
    using V = hn::VFromD<decltype(d)>;
    const V one = hn::Set(d, 1.0f);

    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const V a = hn::LoadU(d, in + i);
        const V absx = hn::Abs(a);
        // Near zero (|x| <= 0.5), direct odd polynomial avoids 1 - erfc(|x|) cancellation.
        const V x2 = hn::Mul(absx, absx);
        V poly = hn::Set(d, -0.0009650470f);
        poly = hn::MulAdd(poly, x2, hn::Set(d,  0.0052239776f));
        poly = hn::MulAdd(poly, x2, hn::Set(d, -0.0268661706f));
        poly = hn::MulAdd(poly, x2, hn::Set(d,  0.1128379167f));
        poly = hn::MulAdd(poly, x2, hn::Set(d, -0.3761263890f));
        poly = hn::MulAdd(poly, x2, hn::Set(d,  1.1283791671f));
        const V z_small = hn::Mul(absx, poly);
        const V z_large = hn::Sub(one, ErfcAbsF32(d, absx));
        V z = hn::IfThenElse(hn::Le(absx, hn::Set(d, 0.5f)), z_small, z_large);
        z = hn::IfThenElse(hn::Ge(absx, hn::Set(d, 3.92f)), one, z);
        z = hn::IfThenElse(hn::IsInf(a), one, z);
        z = hn::IfThenElse(hn::Eq(a, hn::Zero(d)), hn::Zero(d), z);
        z = hn::CopySign(z, a);
        z = hn::IfThenElse(hn::IsNaN(a), a, z);
        hn::StoreU(z, d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = as<f32>(stem::specfun::erf(as<f64>(in[i])));
    }
}

void ErfcLoopF32(const f32* in, f32* out, usize n) {
    const hn::ScalableTag<f32> d;
    const usize lanes = hn::Lanes(d);
    using V = hn::VFromD<decltype(d)>;
    const V two = hn::Set(d, 2.0f);

    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const V a = hn::LoadU(d, in + i);
        if (HWY_LIKELY(hn::AllTrue(d, hn::IsFinite(a)))) {
            const V absx = hn::Abs(a);
            const V ea = ErfcAbsF32(d, absx);
            V res = hn::IfThenElse(hn::Lt(a, hn::Zero(d)), hn::Sub(two, ea), ea);
            res = hn::IfThenElse(hn::Le(a, hn::Set(d, -4.0f)), two, res);
            res = hn::IfThenElse(hn::Eq(a, hn::Zero(d)), hn::Set(d, 1.0f), res);
            hn::StoreU(res, d, out + i);
        } else {
            for (usize j = 0; j < lanes; ++j) {
                out[i + j] = as<f32>(stem::specfun::erfc(as<f64>(in[i + j])));
            }
        }
    }
    for (; i < n; ++i) {
        out[i] = as<f32>(stem::specfun::erfc(as<f64>(in[i])));
    }
}

} // namespace HWY_NAMESPACE
} // namespace stem::specfun
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace stem::specfun {

using keel::as;

namespace {

[[maybe_unused]] inline constexpr usize kSpecfunThreshold = 2048;

template <typename F>
inline void specfun_parallel(usize n, F&& fn) noexcept {
    if (n == 0) return;
#if defined(STEM_SPECFUN_WITH_THREADS)
    keel::parallel_for(n, kSpecfunThreshold, keel::forward<F>(fn));
#else
    fn(as<usize>(0), n);
#endif
}

} // namespace

HWY_EXPORT(ErfLoopF32);
HWY_EXPORT(ErfLoopF64);
HWY_EXPORT(ErfcLoopF32);
HWY_EXPORT(ErfcLoopF64);

template <RealScalar T>
void erf(const T* in, T* out, usize n) noexcept {
    if constexpr (keel::IsSame<T, f32>) {
        const auto kernel = HWY_DYNAMIC_POINTER(ErfLoopF32);
        specfun_parallel(n, [=](usize s, usize e) { kernel(in + s, out + s, e - s); });
    } else {
        const auto kernel = HWY_DYNAMIC_POINTER(ErfLoopF64);
        specfun_parallel(n, [=](usize s, usize e) { kernel(in + s, out + s, e - s); });
    }
}

template <RealScalar T>
void erfc(const T* in, T* out, usize n) noexcept {
    if constexpr (keel::IsSame<T, f32>) {
        const auto kernel = HWY_DYNAMIC_POINTER(ErfcLoopF32);
        specfun_parallel(n, [=](usize s, usize e) { kernel(in + s, out + s, e - s); });
    } else {
        const auto kernel = HWY_DYNAMIC_POINTER(ErfcLoopF64);
        specfun_parallel(n, [=](usize s, usize e) { kernel(in + s, out + s, e - s); });
    }
}

template <RealScalar T>
void erfcx(const T* in, T* out, usize n) noexcept {
    specfun_parallel(n, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = as<T>(stem::specfun::erfcx(as<f64>(in[i])));
    });
}

template <RealScalar T>
void gamma(const T* in, T* out, usize n) noexcept {
    specfun_parallel(n, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = as<T>(stem::specfun::gamma(as<f64>(in[i])));
    });
}

template <RealScalar T>
void gammaln(const T* in, T* out, usize n) noexcept {
    specfun_parallel(n, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = as<T>(stem::specfun::gammaln(as<f64>(in[i])));
    });
}

template void erf<f32>(const f32*, f32*, usize) noexcept;
template void erf<f64>(const f64*, f64*, usize) noexcept;
template void erfc<f32>(const f32*, f32*, usize) noexcept;
template void erfc<f64>(const f64*, f64*, usize) noexcept;
template void erfcx<f32>(const f32*, f32*, usize) noexcept;
template void erfcx<f64>(const f64*, f64*, usize) noexcept;
template void gamma<f32>(const f32*, f32*, usize) noexcept;
template void gamma<f64>(const f64*, f64*, usize) noexcept;
template void gammaln<f32>(const f32*, f32*, usize) noexcept;
template void gammaln<f64>(const f64*, f64*, usize) noexcept;

} // namespace stem::specfun

#endif // HWY_ONCE
