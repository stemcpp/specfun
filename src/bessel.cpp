#include "stem/specfun.h"

#include "keel/math.h"

using namespace keel;

namespace stem::specfun {

namespace {

constexpr f64 kEps = 1e-16;
constexpr f64 kFpMin = 1e-300;
constexpr i32 kMaxIter = 10000;
constexpr f64 kXMin = 2.0;
constexpr f64 kLn2 = 0.693147180559945309417232121458176568;
constexpr f64 kMaxOrder = 1.0e7;

// Modular sin(pi * x) and cos(pi * x) avoiding catastrophic precision loss for large |x|.
f64 sinpi_exact(f64 x) noexcept {
    f64 r = keel::fmod(x, 2.0);
    if (r < 0.0) r += 2.0;
    if (r == 0.0 || r == 1.0) return 0.0;
    if (r == 0.5) return 1.0;
    if (r == 1.5) return -1.0;
    if (r > 1.0) return -keel::sin(kPi * (r - 1.0));
    if (r > 0.5) return keel::sin(kPi * (1.0 - r));
    return keel::sin(kPi * r);
}

f64 cospi_exact(f64 x) noexcept {
    f64 r = keel::fmod(keel::abs(x), 2.0);
    if (r == 0.0) return 1.0;
    if (r == 1.0) return -1.0;
    if (r == 0.5 || r == 1.5) return 0.0;
    if (r > 1.0) r = 2.0 - r;
    if (r > 0.5) return -keel::cos(kPi * (1.0 - r));
    return keel::cos(kPi * r);
}

// Chebyshev evaluation for Temme's gamma1 / gamma2 helper on x in [-0.5, 0.5].
f64 chebev(f64 a, f64 b, const f64* c, i32 m, f64 x) noexcept {
    const f64 y = (2.0 * x - a - b) / (b - a);
    const f64 y2 = 2.0 * y;
    f64 d = 0.0;
    f64 dd = 0.0;
    for (i32 j = m - 1; j >= 1; --j) {
        const f64 sv = d;
        d = y2 * d - dd + c[j];
        dd = sv;
    }
    return y * d - dd + 0.5 * c[0];
}

// Computes Temme's functions for |x| <= 0.5:
//   gam1 = (1/Gamma(1+x) - 1/Gamma(1-x)) / (2x)
//   gam2 = (1/Gamma(1+x) + 1/Gamma(1-x)) / 2
//   gampl = 1 / Gamma(1+x), gammi = 1 / Gamma(1-x).
void beschb(f64 x, f64& gam1, f64& gam2, f64& gampl, f64& gammi) noexcept {
    static constexpr f64 kC1[7] = {
        -1.142022680371168e0, 6.5165112670737e-3,   3.087090173086e-4, -3.4706269649e-6,
        6.9437664e-9,         3.67795e-11,          -1.356e-13,
    };
    static constexpr f64 kC2[8] = {
        1.843740587300905e0,  -7.68528408447867e-2, 1.2719271366546e-3, -4.9717367042e-6,
        -3.31261198e-8,       2.423096e-10,         -1.702e-13,         -1.49e-15,
    };
    const f64 xx = 8.0 * x * x - 1.0;
    gam1 = chebev(-1.0, 1.0, kC1, 7, xx);
    gam2 = chebev(-1.0, 1.0, kC2, 8, xx);
    gampl = gam2 - x * gam1;
    gammi = gam2 + x * gam1;
}

// Computes J_xnu(x), Y_xnu(x), J'_xnu(x), Y'_xnu(x) for x > 0 and xnu >= 0
// via Steed's continued fractions + Temme's series (Numerical Recipes bessjy),
// with power-of-two rescaling to prevent overflow/underflow at large orders.
void bessjy(f64 x, f64 xnu, f64& rj, f64& ry, f64& rjp, f64& ryp) noexcept {
    const i32 nl = (x < kXMin) ? as<i32>(xnu + 0.5)
                               : keel::max(i32{0}, as<i32>(xnu - x + 1.5));
    const f64 xmu = xnu - as<f64>(nl);
    const f64 xmu2 = xmu * xmu;
    const f64 xi = 1.0 / x;
    const f64 xi2 = 2.0 * xi;
    const f64 w = xi2 / kPi;

    i32 isign = 1;
    f64 h = xnu * xi;
    if (h < kFpMin) h = kFpMin;
    f64 b = xi2 * xnu;
    f64 d = 0.0;
    f64 c = h;
    for (i32 i = 1; i <= kMaxIter; ++i) {
        b += xi2;
        d = b - d;
        if (keel::abs(d) < kFpMin) d = kFpMin;
        c = b - 1.0 / c;
        if (keel::abs(c) < kFpMin) c = kFpMin;
        d = 1.0 / d;
        const f64 del = c * d;
        h = del * h;
        if (d < 0.0) isign = -isign;
        if (keel::abs(del - 1.0) < kEps) break;
    }

    f64 rjl = as<f64>(isign);
    f64 rjpl = h * rjl;
    const f64 rjl1 = rjl;
    const f64 rjp1 = rjpl;
    i32 rj_shift = 0;
    f64 fact = xnu * xi;
    for (i32 l = nl; l >= 1; --l) {
        const f64 rjtemp = fact * rjl + rjpl;
        fact -= xi;
        rjpl = fact * rjtemp - rjl;
        rjl = rjtemp;
        const f64 mag = keel::max(keel::abs(rjl), keel::abs(rjpl));
        if (mag > 1.0e100) {
            rjl = keel::ldexp(rjl, -300);
            rjpl = keel::ldexp(rjpl, -300);
            rj_shift += 300;
        }
    }
    if (rjl == 0.0) rjl = kEps;
    const f64 f = rjpl / rjl;

    f64 rjmu = 0.0;
    f64 rymu = 0.0;
    f64 rymup = 0.0;
    f64 ry1 = 0.0;

    if (x < kXMin) {
        const f64 x2 = 0.5 * x;
        const f64 pimu = kPi * xmu;
        fact = (keel::abs(pimu) < kEps) ? 1.0 : (pimu / keel::sin(pimu));
        d = -keel::log(x2);
        f64 e = xmu * d;
        const f64 fact2 = (keel::abs(e) < kEps) ? 1.0 : (keel::sinh(e) / e);
        f64 gam1 = 0.0;
        f64 gam2 = 0.0;
        f64 gampl = 0.0;
        f64 gammi = 0.0;
        beschb(xmu, gam1, gam2, gampl, gammi);
        f64 ff = (2.0 / kPi) * fact * (gam1 * keel::cosh(e) + gam2 * fact2 * d);
        e = keel::exp(e);
        f64 p = e / (gampl * kPi);
        f64 q = 1.0 / (e * kPi * gammi);
        const f64 pimu2 = 0.5 * pimu;
        const f64 fact3 = (keel::abs(pimu2) < kEps) ? 1.0 : (keel::sin(pimu2) / pimu2);
        const f64 r = kPi * pimu2 * fact3 * fact3;
        c = 1.0;
        d = -x2 * x2;
        f64 sum = ff + r * q;
        f64 sum1 = p;
        for (i32 i = 1; i <= kMaxIter; ++i) {
            const f64 fi = as<f64>(i);
            ff = (fi * ff + p + q) / (fi * fi - xmu2);
            c *= d / fi;
            p /= (fi - xmu);
            q /= (fi + xmu);
            const f64 del = c * (ff + r * q);
            sum += del;
            const f64 del1 = c * p - fi * del;
            sum1 += del1;
            if (keel::abs(del) < (1.0 + keel::abs(sum)) * kEps) break;
        }
        rymu = -sum;
        ry1 = -sum1 * xi2;
        rymup = xmu * xi * rymu - ry1;
        rjmu = w / (rymup - f * rymu);
    } else {
        f64 a = 0.25 - xmu2;
        f64 pq = -0.5 * xi;
        f64 q = 1.0;
        const f64 br = 2.0 * x;
        f64 bi = 2.0;
        fact = a * xi / (pq * pq + q * q);
        f64 cr = br + q * fact;
        f64 ci = bi + pq * fact;
        f64 den = br * br + bi * bi;
        f64 dr = br / den;
        f64 di = -bi / den;
        f64 dlr = cr * dr - ci * di;
        f64 dli = cr * di + ci * dr;
        f64 temp = pq * dlr - q * dli;
        q = pq * dli + q * dlr;
        pq = temp;
        for (i32 i = 2; i <= kMaxIter; ++i) {
            a += as<f64>(2 * (i - 1));
            bi += 2.0;
            dr = a * dr + br;
            di = a * di + bi;
            if (keel::abs(dr) + keel::abs(di) < kFpMin) dr = kFpMin;
            fact = a / (cr * cr + ci * ci);
            cr = br + cr * fact;
            ci = bi - ci * fact;
            if (keel::abs(cr) + keel::abs(ci) < kFpMin) cr = kFpMin;
            den = dr * dr + di * di;
            dr /= den;
            di /= -den;
            dlr = cr * dr - ci * di;
            dli = cr * di + ci * dr;
            temp = pq * dlr - q * dli;
            q = pq * dli + q * dlr;
            pq = temp;
            if (keel::abs(dlr - 1.0) + keel::abs(dli) < kEps) break;
        }
        const f64 gam = (pq - f) / q;
        rjmu = keel::sqrt(w / ((pq - f) * gam + q));
        rjmu = (rjl >= 0.0) ? keel::abs(rjmu) : -keel::abs(rjmu);
        rymu = rjmu * gam;
        rymup = rymu * (pq + q / gam);
        ry1 = xmu * xi * rymu - rymup;
    }

    fact = rjmu / rjl;
    rj = keel::ldexp(rjl1 * fact, -rj_shift);
    rjp = keel::ldexp(rjp1 * fact, -rj_shift);
    for (i32 i = 1; i <= nl; ++i) {
        const f64 rytemp = (xmu + as<f64>(i)) * xi2 * ry1 - rymu;
        rymu = ry1;
        ry1 = rytemp;
        if (is_inf(rymu)) break;
    }
    ry = rymu;
    ryp = xnu * xi * rymu - ry1;
}

// Computes exponentially scaled modified Bessel functions for x > 0 and xnu >= 0:
//   I_xnu(x) = ri_s * exp(x) * 2^(-ri_shift)
//   K_xnu(x) = rk_s * exp(-x) * 2^(rk_shift)
// Completely avoids exp(-x) underflow for x > 700 and intermediate recurrence overflow for large xnu.
void bessik_scaled(f64 x, f64 xnu, f64& ri_s, i32& ri_shift, f64& rk_s, i32& rk_shift) noexcept {
    const i32 nl = as<i32>(xnu + 0.5);
    const f64 xmu = xnu - as<f64>(nl);
    const f64 xmu2 = xmu * xmu;
    const f64 xi = 1.0 / x;
    const f64 xi2 = 2.0 * xi;

    f64 h = xnu * xi;
    if (h < kFpMin) h = kFpMin;
    f64 b = xi2 * xnu;
    f64 d = 0.0;
    f64 c = h;
    for (i32 i = 1; i <= kMaxIter; ++i) {
        b += xi2;
        d = 1.0 / (b + d);
        c = b + 1.0 / c;
        const f64 del = c * d;
        h = del * h;
        if (keel::abs(del - 1.0) < kEps) break;
    }

    f64 ril = 1.0;
    f64 ripl = h;
    const f64 ril1 = 1.0;
    ri_shift = 0;
    f64 fact = xnu * xi;
    for (i32 l = nl; l >= 1; --l) {
        const f64 ritemp = fact * ril + ripl;
        fact -= xi;
        ripl = fact * ritemp + ril;
        ril = ritemp;
        const f64 mag = keel::max(keel::abs(ril), keel::abs(ripl));
        if (mag > 1.0e100) {
            ril = keel::ldexp(ril, -300);
            ripl = keel::ldexp(ripl, -300);
            ri_shift += 300;
        }
    }
    const f64 f = ripl / ril;

    // rkmu_s = exp(x) * K_xmu(x), rk1_s = exp(x) * K_{xmu+1}(x)
    f64 rkmu_s = 0.0;
    f64 rk1_s = 0.0;
    if (x < kXMin) {
        const f64 x2 = 0.5 * x;
        const f64 pimu = kPi * xmu;
        fact = (keel::abs(pimu) < kEps) ? 1.0 : (pimu / keel::sin(pimu));
        d = -keel::log(x2);
        f64 e = xmu * d;
        const f64 fact2 = (keel::abs(e) < kEps) ? 1.0 : (keel::sinh(e) / e);
        f64 gam1 = 0.0;
        f64 gam2 = 0.0;
        f64 gampl = 0.0;
        f64 gammi = 0.0;
        beschb(xmu, gam1, gam2, gampl, gammi);
        f64 ff = fact * (gam1 * keel::cosh(e) + gam2 * fact2 * d);
        f64 sum = ff;
        e = keel::exp(e);
        f64 p = 0.5 * e / gampl;
        f64 q = 0.5 / (e * gammi);
        c = 1.0;
        d = x2 * x2;
        f64 sum1 = p;
        for (i32 i = 1; i <= kMaxIter; ++i) {
            const f64 fi = as<f64>(i);
            ff = (fi * ff + p + q) / (fi * fi - xmu2);
            c *= d / fi;
            p /= (fi - xmu);
            q /= (fi + xmu);
            const f64 del = c * ff;
            sum += del;
            const f64 del1 = c * (p - fi * ff);
            sum1 += del1;
            if (keel::abs(del) < keel::abs(sum) * kEps) break;
        }
        const f64 ex = keel::exp(x);
        rkmu_s = sum * ex;
        rk1_s = (sum1 * xi2) * ex;
    } else {
        b = 2.0 * (1.0 + x);
        d = 1.0 / b;
        f64 delh = d;
        h = delh;
        f64 q1 = 0.0;
        f64 q2 = 1.0;
        const f64 a1 = 0.25 - xmu2;
        f64 q = a1;
        f64 c_cf = a1;
        f64 a = -a1;
        f64 s = 1.0 + q * delh;
        for (i32 i = 2; i <= kMaxIter; ++i) {
            const f64 fi = as<f64>(i);
            a -= 2.0 * (fi - 1.0);
            c_cf = -a * c_cf / fi;
            const f64 qnew = (q1 - b * q2) / a;
            q1 = q2;
            q2 = qnew;
            q += c_cf * qnew;
            b += 2.0;
            d = 1.0 / (b + a * d);
            delh = (b * d - 1.0) * delh;
            h += delh;
            const f64 dels = q * delh;
            s += dels;
            if (keel::abs(dels / s) < kEps) break;
        }
        h = a1 * h;
        rkmu_s = keel::sqrt(kPi / (2.0 * x)) / s;
        rk1_s = rkmu_s * (xmu + x + 0.5 - h) * xi;
    }

    const f64 rkmup_s = xmu * xi * rkmu_s - rk1_s;
    const f64 rimu_s = xi / (f * rkmu_s - rkmup_s);
    ri_s = (rimu_s * ril1) / ril;

    rk_shift = 0;
    for (i32 i = 1; i <= nl; ++i) {
        const f64 rktemp = (xmu + as<f64>(i)) * xi2 * rk1_s + rkmu_s;
        rkmu_s = rk1_s;
        rk1_s = rktemp;
        if (keel::abs(rk1_s) > 1.0e100) {
            rkmu_s = keel::ldexp(rkmu_s, -300);
            rk1_s = keel::ldexp(rk1_s, -300);
            rk_shift += 300;
        }
    }
    rk_s = rkmu_s;
}

f64 combine_scaled(f64 val_s, i32 shift_pow2, f64 exp_arg) noexcept {
    if (val_s == 0.0) return 0.0;
    if (shift_pow2 == 0 && keel::abs(exp_arg) < 700.0) {
        return val_s * keel::exp(exp_arg);
    }
    const f64 sign = (val_s < 0.0) ? -1.0 : 1.0;
    const f64 log_res = keel::log(keel::abs(val_s)) + as<f64>(shift_pow2) * kLn2 + exp_arg;
    if (log_res > 709.782712893384) return sign * Limits<f64>::infinity();
    if (log_res < -745.1332191019412) return 0.0;
    return sign * keel::exp(log_res);
}

bool is_near_integer(f64 v) noexcept { return is_finite(v) && keel::abs(v - keel::round(v)) < 1e-12; }

} // namespace

// ============================================================================
// 5. Bessel, Modified Bessel & Hankel Functions
// ============================================================================

f64 besselj(f64 nu, f64 x) noexcept {
    if (is_nan(nu) || is_nan(x) || is_inf(nu)) return Limits<f64>::quiet_nan();
    if (x == 0.0) {
        if (nu == 0.0) return 1.0;
        if (nu > 0.0) return 0.0;
        if (is_near_integer(nu)) return 0.0;
        return Limits<f64>::infinity();
    }
    if (is_inf(x)) return 0.0;
    if (keel::abs(nu) > kMaxOrder) return Limits<f64>::quiet_nan();
    if (x < 0.0) {
        if (!is_near_integer(nu)) return Limits<f64>::quiet_nan();
        const i64 n = as<i64>(keel::round(nu));
        const f64 v = besselj(nu, -x);
        return (n & 1) ? -v : v;
    }
    if (nu < 0.0) {
        const f64 anu = -nu;
        if (is_near_integer(anu)) {
            const i64 n = as<i64>(keel::round(anu));
            f64 rj = 0.0, ry = 0.0, rjp = 0.0, ryp = 0.0;
            bessjy(x, anu, rj, ry, rjp, ryp);
            return (n & 1) ? -rj : rj;
        }
        f64 rj = 0.0, ry = 0.0, rjp = 0.0, ryp = 0.0;
        bessjy(x, anu, rj, ry, rjp, ryp);
        return cospi_exact(anu) * rj - sinpi_exact(anu) * ry;
    }
    f64 rj = 0.0, ry = 0.0, rjp = 0.0, ryp = 0.0;
    bessjy(x, nu, rj, ry, rjp, ryp);
    return rj;
}

f64 besselj(f64 nu, f64 x, bool /*scale*/) noexcept {
    return besselj(nu, x);
}

f64 bessely(f64 nu, f64 x) noexcept {
    if (is_nan(nu) || is_nan(x) || is_inf(nu)) return Limits<f64>::quiet_nan();
    if (x < 0.0) return Limits<f64>::quiet_nan();
    if (x == 0.0) return -Limits<f64>::infinity();
    if (is_inf(x)) return 0.0;
    if (keel::abs(nu) > kMaxOrder) return Limits<f64>::quiet_nan();
    if (nu < 0.0) {
        const f64 anu = -nu;
        if (is_near_integer(anu)) {
            const i64 n = as<i64>(keel::round(anu));
            f64 rj = 0.0, ry = 0.0, rjp = 0.0, ryp = 0.0;
            bessjy(x, anu, rj, ry, rjp, ryp);
            return (n & 1) ? -ry : ry;
        }
        f64 rj = 0.0, ry = 0.0, rjp = 0.0, ryp = 0.0;
        bessjy(x, anu, rj, ry, rjp, ryp);
        return sinpi_exact(anu) * rj + cospi_exact(anu) * ry;
    }
    f64 rj = 0.0, ry = 0.0, rjp = 0.0, ryp = 0.0;
    bessjy(x, nu, rj, ry, rjp, ryp);
    return ry;
}

f64 bessely(f64 nu, f64 x, bool /*scale*/) noexcept {
    return bessely(nu, x);
}

f64 besseli(f64 nu, f64 x) noexcept {
    if (is_nan(nu) || is_nan(x) || is_inf(nu)) return Limits<f64>::quiet_nan();
    if (x == 0.0) {
        if (nu == 0.0) return 1.0;
        if (nu > 0.0) return 0.0;
        if (is_near_integer(nu)) return 0.0;
        return Limits<f64>::infinity();
    }
    if (x < 0.0) {
        if (!is_near_integer(nu)) return Limits<f64>::quiet_nan();
        const i64 n = as<i64>(keel::round(nu));
        const f64 v = besseli(nu, -x);
        return (n & 1) ? -v : v;
    }
    if (is_inf(x)) return Limits<f64>::infinity();
    if (keel::abs(nu) > kMaxOrder) return Limits<f64>::quiet_nan();
    if (nu < 0.0) {
        const f64 anu = -nu;
        f64 ri_s = 0.0, rk_s = 0.0;
        i32 ri_shift = 0, rk_shift = 0;
        bessik_scaled(x, anu, ri_s, ri_shift, rk_s, rk_shift);
        const f64 ri = combine_scaled(ri_s, -ri_shift, x);
        if (is_near_integer(anu)) return ri;
        const f64 rk = combine_scaled(rk_s, rk_shift, -x);
        return ri + (2.0 / kPi) * sinpi_exact(anu) * rk;
    }
    f64 ri_s = 0.0, rk_s = 0.0;
    i32 ri_shift = 0, rk_shift = 0;
    bessik_scaled(x, nu, ri_s, ri_shift, rk_s, rk_shift);
    return combine_scaled(ri_s, -ri_shift, x);
}

f64 besseli(f64 nu, f64 x, bool scale) noexcept {
    if (!scale) return besseli(nu, x);
    if (is_nan(nu) || is_nan(x) || is_inf(nu)) return Limits<f64>::quiet_nan();
    if (x == 0.0) {
        if (nu == 0.0) return 1.0;
        if (nu > 0.0 || is_near_integer(nu)) return 0.0;
        return Limits<f64>::infinity();
    }
    if (x < 0.0) {
        if (!is_near_integer(nu)) return Limits<f64>::quiet_nan();
        const i64 n = as<i64>(keel::round(nu));
        const f64 v = besseli(nu, -x, true);
        return (n & 1) ? -v : v;
    }
    if (is_inf(x)) return 0.0;
    if (keel::abs(nu) > kMaxOrder) return Limits<f64>::quiet_nan();
    if (nu < 0.0) {
        const f64 anu = -nu;
        f64 ri_s = 0.0, rk_s = 0.0;
        i32 ri_shift = 0, rk_shift = 0;
        bessik_scaled(x, anu, ri_s, ri_shift, rk_s, rk_shift);
        const f64 ri_sc = combine_scaled(ri_s, -ri_shift, 0.0);
        if (is_near_integer(anu)) return ri_sc;
        const f64 rk_sc = combine_scaled(rk_s, rk_shift, -2.0 * x);
        return ri_sc + (2.0 / kPi) * sinpi_exact(anu) * rk_sc;
    }
    f64 ri_s = 0.0, rk_s = 0.0;
    i32 ri_shift = 0, rk_shift = 0;
    bessik_scaled(x, nu, ri_s, ri_shift, rk_s, rk_shift);
    return combine_scaled(ri_s, -ri_shift, 0.0);
}

f64 besselk(f64 nu, f64 x) noexcept {
    if (is_nan(nu) || is_nan(x) || is_inf(nu)) return Limits<f64>::quiet_nan();
    if (x < 0.0) return Limits<f64>::quiet_nan();
    if (x == 0.0) return Limits<f64>::infinity();
    if (is_inf(x)) return 0.0;
    const f64 anu = keel::abs(nu); // K_{-nu}(x) = K_nu(x)
    if (anu > kMaxOrder) return Limits<f64>::quiet_nan();
    f64 ri_s = 0.0, rk_s = 0.0;
    i32 ri_shift = 0, rk_shift = 0;
    bessik_scaled(x, anu, ri_s, ri_shift, rk_s, rk_shift);
    return combine_scaled(rk_s, rk_shift, -x);
}

f64 besselk(f64 nu, f64 x, bool scale) noexcept {
    if (!scale) return besselk(nu, x);
    if (is_nan(nu) || is_nan(x) || is_inf(nu)) return Limits<f64>::quiet_nan();
    if (x < 0.0) return Limits<f64>::quiet_nan();
    if (x == 0.0) return Limits<f64>::infinity();
    if (is_inf(x)) return 0.0;
    const f64 anu = keel::abs(nu);
    if (anu > kMaxOrder) return Limits<f64>::quiet_nan();
    f64 ri_s = 0.0, rk_s = 0.0;
    i32 ri_shift = 0, rk_shift = 0;
    bessik_scaled(x, anu, ri_s, ri_shift, rk_s, rk_shift);
    return combine_scaled(rk_s, rk_shift, 0.0);
}

c64 besselh(f64 nu, f64 x, HankelKind kind) noexcept {
    if (kind != HankelKind::First && kind != HankelKind::Second) {
        const f64 nan = Limits<f64>::quiet_nan();
        return c64(nan, nan);
    }
    const f64 sign = (kind == HankelKind::First) ? 1.0 : -1.0;
    return c64(besselj(nu, x), sign * bessely(nu, x));
}

c64 besselh(f64 nu, f64 x, HankelKind kind, bool scale) noexcept {
    const c64 h = besselh(nu, x, kind);
    if (!scale || is_nan(h.real()) || is_nan(h.imag())) return h;
    const f64 angle = (kind == HankelKind::First) ? -x : x;
    return h * c64(keel::cos(angle), keel::sin(angle));
}

namespace {

c64 pow_c64_f64(c64 w, f64 p) noexcept {
    if (p == 0.0) return c64(1.0, 0.0);
    const f64 r = keel::abs(w);
    if (r == 0.0) return (p > 0.0) ? c64(0.0, 0.0) : c64(Limits<f64>::infinity(), 0.0);
    const f64 theta = keel::arg(w);
    const f64 rp = keel::pow(r, p);
    return c64(rp * keel::cos(p * theta), rp * keel::sin(p * theta));
}

c64 exp_imag_pi_mult(f64 nu) noexcept {
    return c64(cospi_exact(nu), sinpi_exact(nu));
}

c64 combine_scaled_c64(c64 val_s, i32 shift_pow2, c64 exp_arg) noexcept {
    const f64 av = keel::abs(val_s);
    if (av == 0.0) return c64(0.0, 0.0);
    if (shift_pow2 == 0 && keel::abs(exp_arg.real()) < 700.0) {
        return val_s * keel::exp(exp_arg);
    }
    const f64 log_mag = keel::log(av) + as<f64>(shift_pow2) * kLn2 + exp_arg.real();
    if (log_mag < -745.1332191019412) return c64(0.0, 0.0);
    const f64 ang = keel::arg(val_s) + exp_arg.imag();
    if (log_mag > 709.782712893384) {
        return Limits<f64>::infinity() * c64(keel::cos(ang), keel::sin(ang));
    }
    const f64 mag = keel::exp(log_mag);
    return c64(mag * keel::cos(ang), mag * keel::sin(ang));
}

// Complex I_xnu(w) and K_xnu(w) for Re(w) >= 0, w != 0, xnu >= 0:
//   I_xnu(w) = ri_s * exp(w) * 2^(-ri_shift)
//   K_xnu(w) = rk_s * exp(-w) * 2^(rk_shift)
void bessik_c64_rhp_scaled(c64 w, f64 xnu, c64& ri_s, i32& ri_shift, c64& rk_s,
                           i32& rk_shift) noexcept {
    const i32 nl = as<i32>(xnu + 0.5);
    const f64 xmu = xnu - as<f64>(nl);
    const f64 xmu2 = xmu * xmu;
    const c64 wi = c64(1.0, 0.0) / w;
    const c64 wi2 = c64(2.0, 0.0) * wi;

    if (keel::abs(w) < 4.0) {
        // Direct Frobenius series for I_xnu(w).
        const f64 g0 = stem::specfun::gamma(xnu + 1.0);
        c64 term = pow_c64_f64(0.5 * w, xnu) / g0;
        c64 isum = term;
        const c64 w2_4 = 0.25 * w * w;
        for (i32 k = 1; k <= 100; ++k) {
            const f64 fk = as<f64>(k);
            term *= w2_4 / (fk * (xnu + fk));
            isum += term;
            if (k > 3 && keel::abs(term) <= 1e-16 * (1.0 + keel::abs(isum))) break;
        }
        const c64 ew_neg = keel::exp(-w);
        ri_s = isum * ew_neg;
        ri_shift = 0;

        // Complex Temme series for K_xmu(w), K_{xmu+1}(w).
        const c64 w2 = 0.5 * w;
        const f64 pimu = kPi * xmu;
        const f64 fact = (keel::abs(pimu) < kEps) ? 1.0 : (pimu / keel::sin(pimu));
        const c64 d_log = -keel::log(w2);
        const c64 e_arg = xmu * d_log;
        const c64 fact2 = (keel::abs(e_arg) < 1e-6)
            ? (c64(1.0, 0.0) + e_arg * e_arg * (1.0 / 6.0))
            : (keel::sinh(e_arg) / e_arg);
        f64 gam1 = 0.0, gam2 = 0.0, gampl = 0.0, gammi = 0.0;
        beschb(xmu, gam1, gam2, gampl, gammi);
        c64 ff = fact * (gam1 * keel::cosh(e_arg) + gam2 * fact2 * d_log);
        c64 sum = ff;
        const c64 ee = keel::exp(e_arg);
        c64 p = (0.5 / gampl) * ee;
        c64 q = (0.5 / gammi) / ee;
        c64 c_ser(1.0, 0.0);
        const c64 d_sq = w2 * w2;
        c64 sum1 = p;
        for (i32 i = 1; i <= 200; ++i) {
            const f64 fi = as<f64>(i);
            ff = (fi * ff + p + q) / (fi * fi - xmu2);
            c_ser *= d_sq / fi;
            p /= (fi - xmu);
            q /= (fi + xmu);
            const c64 del = c_ser * ff;
            sum += del;
            const c64 del1 = c_ser * (p - fi * ff);
            sum1 += del1;
            if (keel::abs(del) < (1.0 + keel::abs(sum)) * kEps) break;
        }
        const c64 ew_pos = keel::exp(w);
        c64 rkmu_s = sum * ew_pos;
        c64 rk1_s = (sum1 * wi2) * ew_pos;
        rk_shift = 0;
        for (i32 i = 1; i <= nl; ++i) {
            const c64 rktemp = (xmu + as<f64>(i)) * wi2 * rk1_s + rkmu_s;
            rkmu_s = rk1_s;
            rk1_s = rktemp;
            if (keel::abs(rk1_s) > 1.0e100) {
                rkmu_s = c64(keel::ldexp(rkmu_s.real(), -300), keel::ldexp(rkmu_s.imag(), -300));
                rk1_s = c64(keel::ldexp(rk1_s.real(), -300), keel::ldexp(rk1_s.imag(), -300));
                rk_shift += 300;
            }
        }
        rk_s = rkmu_s;
        return;
    }

    // Complex CF1 for I'_xnu(w) / I_xnu(w).
    c64 h = xnu * wi;
    if (keel::abs(h) < kFpMin) h = c64(kFpMin, 0.0);
    c64 b = wi2 * xnu;
    c64 d(0.0, 0.0);
    c64 c = h;
    for (i32 i = 1; i <= kMaxIter; ++i) {
        b += wi2;
        d = c64(1.0, 0.0) / (b + d);
        c = b + c64(1.0, 0.0) / c;
        const c64 del = c * d;
        h = del * h;
        if (keel::abs(del - c64(1.0, 0.0)) < kEps) break;
    }

    c64 ril(1.0, 0.0);
    c64 ripl = h;
    const c64 ril1(1.0, 0.0);
    ri_shift = 0;
    c64 fact = xnu * wi;
    for (i32 l = nl; l >= 1; --l) {
        const c64 ritemp = fact * ril + ripl;
        fact -= wi;
        ripl = fact * ritemp + ril;
        ril = ritemp;
        const f64 mag = keel::max(keel::abs(ril), keel::abs(ripl));
        if (mag > 1.0e100) {
            ril = c64(keel::ldexp(ril.real(), -300), keel::ldexp(ril.imag(), -300));
            ripl = c64(keel::ldexp(ripl.real(), -300), keel::ldexp(ripl.imag(), -300));
            ri_shift += 300;
        }
    }
    const c64 f = ripl / ril;

    // Complex Temme continued fraction for K_xmu(w), K_{xmu+1}(w).
    c64 b_cf = 2.0 * (c64(1.0, 0.0) + w);
    c64 d_cf = c64(1.0, 0.0) / b_cf;
    c64 delh = d_cf;
    c64 h_cf = delh;
    c64 q1(0.0, 0.0);
    c64 q2(1.0, 0.0);
    const f64 a1 = 0.25 - xmu2;
    c64 q_cf(a1, 0.0);
    c64 c_cf(a1, 0.0);
    f64 a = -a1;
    c64 s(1.0 + a1 * delh.real(), a1 * delh.imag());
    for (i32 i = 2; i <= kMaxIter; ++i) {
        const f64 fi = as<f64>(i);
        a -= 2.0 * (fi - 1.0);
        c_cf = -a * c_cf / fi;
        const c64 qnew = (q1 - b_cf * q2) / a;
        q1 = q2;
        q2 = qnew;
        q_cf += c_cf * qnew;
        b_cf += c64(2.0, 0.0);
        d_cf = c64(1.0, 0.0) / (b_cf + a * d_cf);
        delh = (b_cf * d_cf - c64(1.0, 0.0)) * delh;
        h_cf += delh;
        const c64 dels = q_cf * delh;
        s += dels;
        if (keel::abs(dels) < keel::abs(s) * kEps) break;
    }
    h_cf = a1 * h_cf;
    c64 rkmu_s = keel::sqrt(c64(0.5 * kPi, 0.0) * wi) / s;
    c64 rk1_s = rkmu_s * (c64(xmu + 0.5, 0.0) + w - h_cf) * wi;

    const c64 rkmup_s = xmu * wi * rkmu_s - rk1_s;
    const c64 rimu_s = wi / (f * rkmu_s - rkmup_s);
    ri_s = (rimu_s * ril1) / ril;

    rk_shift = 0;
    for (i32 i = 1; i <= nl; ++i) {
        const c64 rktemp = (xmu + as<f64>(i)) * wi2 * rk1_s + rkmu_s;
        rkmu_s = rk1_s;
        rk1_s = rktemp;
        if (keel::abs(rk1_s) > 1.0e100) {
            rkmu_s = c64(keel::ldexp(rkmu_s.real(), -300), keel::ldexp(rkmu_s.imag(), -300));
            rk1_s = c64(keel::ldexp(rk1_s.real(), -300), keel::ldexp(rk1_s.imag(), -300));
            rk_shift += 300;
        }
    }
    rk_s = rkmu_s;
}

void bessjy_rhp_c64(f64 nu, c64 z, bool scale, c64& rj, c64& ry) noexcept {
    // Assumes nu >= 0, Re(z) >= 0, z != 0.
    if (keel::abs(z) < 4.0) {
        const f64 g0 = stem::specfun::gamma(nu + 1.0);
        c64 term = pow_c64_f64(0.5 * z, nu) / g0;
        c64 jsum = term;
        const c64 neg_z2_4 = -(0.25 * z * z);
        for (i32 k = 1; k <= 100; ++k) {
            const f64 fk = as<f64>(k);
            term *= neg_z2_4 / (fk * (nu + fk));
            jsum += term;
            if (k > 3 && keel::abs(term) <= 1e-16 * (1.0 + keel::abs(jsum))) break;
        }

        const i32 nl = as<i32>(nu + 0.5);
        const f64 xmu = nu - as<f64>(nl);
        const f64 xmu2 = xmu * xmu;
        const c64 z2 = 0.5 * z;
        const c64 zi2 = c64(2.0, 0.0) / z;
        const f64 pimu = kPi * xmu;
        const f64 fact = (keel::abs(pimu) < kEps) ? 1.0 : (pimu / keel::sin(pimu));
        const c64 d_log = -keel::log(z2);
        const c64 e_arg = xmu * d_log;
        const c64 fact2 = (keel::abs(e_arg) < 1e-6)
            ? (c64(1.0, 0.0) + e_arg * e_arg * (1.0 / 6.0))
            : (keel::sinh(e_arg) / e_arg);
        f64 gam1 = 0.0, gam2 = 0.0, gampl = 0.0, gammi = 0.0;
        beschb(xmu, gam1, gam2, gampl, gammi);
        c64 ff = (2.0 / kPi) * fact * (gam1 * keel::cosh(e_arg) + gam2 * fact2 * d_log);
        const c64 ee = keel::exp(e_arg);
        c64 p = ee / (gampl * kPi);
        c64 q = 1.0 / (ee * kPi * gammi);
        const f64 pimu2 = 0.5 * pimu;
        const f64 fact3 = (keel::abs(pimu2) < kEps) ? 1.0 : (keel::sin(pimu2) / pimu2);
        const f64 r = kPi * pimu2 * fact3 * fact3;
        c64 c_ser(1.0, 0.0);
        const c64 d_sq = -(z2 * z2);
        c64 sum = ff + r * q;
        c64 sum1 = p;
        for (i32 i = 1; i <= 200; ++i) {
            const f64 fi = as<f64>(i);
            ff = (fi * ff + p + q) / (fi * fi - xmu2);
            c_ser *= d_sq / fi;
            p /= (fi - xmu);
            q /= (fi + xmu);
            const c64 del = c_ser * (ff + r * q);
            sum += del;
            const c64 del1 = c_ser * p - fi * del;
            sum1 += del1;
            if (keel::abs(del) < (1.0 + keel::abs(sum)) * kEps) break;
        }
        c64 rymu = -sum;
        c64 ry1 = -sum1 * zi2;
        for (i32 i = 1; i <= nl; ++i) {
            const c64 rytemp = (xmu + as<f64>(i)) * zi2 * ry1 - rymu;
            rymu = ry1;
            ry1 = rytemp;
            if (!is_finite(rymu.real()) || !is_finite(rymu.imag())) break;
        }
        const f64 sc = scale ? keel::exp(-keel::abs(z.imag())) : 1.0;
        rj = jsum * sc;
        ry = rymu * sc;
        return;
    }

    const bool upper_half = (z.imag() >= 0.0);
    const c64 w = upper_half ? c64(z.imag(), -z.real()) : c64(-z.imag(), z.real());
    c64 ri_s{}, rk_s{};
    i32 ri_shift = 0, rk_shift = 0;
    bessik_c64_rhp_scaled(w, nu, ri_s, ri_shift, rk_s, rk_shift);

    const f64 half_pi_nu = 0.5 * nu;
    const c64 rot = exp_imag_pi_mult(upper_half ? half_pi_nu : -half_pi_nu);
    const c64 inv_rot = c64(rot.real(), -rot.imag());
    const f64 sc_shift = scale ? -keel::abs(z.imag()) : 0.0;
    // I_nu(w) = ri_s * exp(w) * 2^(-ri_shift); scale by exp(-|Im(z)|) when requested.
    rj = rot * combine_scaled_c64(ri_s, -ri_shift, w + c64(sc_shift, 0.0));

    // H1(z) = (-2i/pi) * e^{-i*nu*pi/2} * K_nu(-iz) for Im(z) >= 0;
    // H2(z) = (+2i/pi) * e^{+i*nu*pi/2} * K_nu(+iz) for Im(z) < 0.
    const c64 k_val = combine_scaled_c64(rk_s, rk_shift, -w + c64(sc_shift, 0.0));
    if (upper_half) {
        const c64 h1 = c64(0.0, -2.0 / kPi) * inv_rot * k_val;
        ry = c64(0.0, -1.0) * (h1 - rj);
    } else {
        const c64 h2 = c64(0.0, 2.0 / kPi) * inv_rot * k_val;
        ry = c64(0.0, 1.0) * (h2 - rj);
    }
}

void bessjy_nonneg_nu_c64(f64 nu, c64 z, bool scale, c64& rj, c64& ry) noexcept {
    if (z.real() >= 0.0) {
        bessjy_rhp_c64(nu, z, scale, rj, ry);
        return;
    }
    const f64 m = (z.imag() >= 0.0) ? 1.0 : -1.0;
    c64 j0{}, y0{};
    bessjy_rhp_c64(nu, -z, scale, j0, y0);
    const f64 cp = cospi_exact(nu);
    const f64 sp = sinpi_exact(nu);
    const c64 ep(cp, m * sp);
    const c64 em(cp, -m * sp);
    rj = ep * j0;
    ry = em * y0 + c64(0.0, 2.0 * m * cp) * j0;
}

void bessjy_c64_pair(f64 nu, c64 z, bool scale, c64& rj, c64& ry) noexcept {
    if (nu >= 0.0) {
        bessjy_nonneg_nu_c64(nu, z, scale, rj, ry);
        return;
    }
    const f64 anu = -nu;
    c64 j0{}, y0{};
    bessjy_nonneg_nu_c64(anu, z, scale, j0, y0);
    if (is_near_integer(anu)) {
        const i64 n = as<i64>(keel::round(anu));
        const f64 sgn = (n & 1) ? -1.0 : 1.0;
        rj = sgn * j0;
        ry = sgn * y0;
        return;
    }
    const f64 cp = cospi_exact(anu);
    const f64 sp = sinpi_exact(anu);
    rj = cp * j0 - sp * y0;
    ry = sp * j0 + cp * y0;
}

void bessik_c64_pair(f64 nu, c64 z, bool scale, c64& ri, c64& rk) noexcept {
    // Handles any non-zero finite z by reflecting Re(z) < 0 to RHP via analytic continuation.
    const f64 anu = keel::abs(nu);
    const c64 z0 = (z.real() < 0.0) ? (-z) : z;
    c64 ri_s{}, rk_s{};
    i32 ri_shift = 0, rk_shift = 0;
    bessik_c64_rhp_scaled(z0, anu, ri_s, ri_shift, rk_s, rk_shift);

    // Unscaled/I-scaled evaluation at z0 (I_scaled = exp(-Re(z0)) * I, K_scaled = exp(z0) * K).
    const c64 i_exp = scale ? (z0 - c64(keel::abs(z0.real()), 0.0)) : z0;
    const c64 ri0 = combine_scaled_c64(ri_s, -ri_shift, i_exp);
    c64 rk0{};
    if (scale) {
        // K_scaled(z) = exp(z) * K(z): at z0, exp(-z0) * K_scaled(z0) => net exp(z - z0).
        const c64 k_exp = (z.real() < 0.0) ? c64(2.0 * z.real(), 2.0 * z.imag()) : c64(0.0, 0.0);
        rk0 = combine_scaled_c64(rk_s, rk_shift, k_exp);
    } else {
        rk0 = combine_scaled_c64(rk_s, rk_shift, -z0);
    }

    c64 rk_pos = rk0;
    if (z.real() < 0.0) {
        const f64 m = (z.imag() >= 0.0) ? 1.0 : -1.0;
        const f64 cp = cospi_exact(anu);
        const f64 sp = sinpi_exact(anu);
        const c64 e_neg_m(cp, -m * sp);
        // For Re(z) < 0, scaled I has exp(-|Re(z)|) and z = z0 * e^{i*m*pi}.
        if (scale) {
            const c64 ri0_for_k = combine_scaled_c64(ri_s, -ri_shift, z0 + z);
            rk_pos = e_neg_m * rk0 + c64(0.0, -m * kPi) * ri0_for_k;
        } else {
            rk_pos = e_neg_m * rk0 + c64(0.0, -m * kPi) * ri0;
        }
    }
    rk = rk_pos; // K_{-nu} = K_nu.

    if (nu >= 0.0) {
        if (z.real() < 0.0) {
            const f64 m = (z.imag() >= 0.0) ? 1.0 : -1.0;
            ri = c64(cospi_exact(nu), m * sinpi_exact(nu)) * ri0;
        } else {
            ri = ri0;
        }
        return;
    }

    c64 rk_for_neg = rk0;
    if (scale && !is_near_integer(anu)) {
        // Need exp(-Re(z0)) * K_anu(z0) = rk_s * 2^rk_shift * exp(-z0 - Re(z0)).
        rk_for_neg = combine_scaled_c64(rk_s, rk_shift, -z0 - c64(keel::abs(z0.real()), 0.0));
    }
    const c64 ri0_neg = is_near_integer(anu) ? ri0 : (ri0 + (2.0 / kPi) * sinpi_exact(anu) * rk_for_neg);
    if (z.real() < 0.0) {
        const f64 m = (z.imag() >= 0.0) ? 1.0 : -1.0;
        ri = c64(cospi_exact(nu), m * sinpi_exact(nu)) * ri0_neg;
    } else {
        ri = ri0_neg;
    }
}

} // namespace

c64 besselj_c64(f64 nu, c64 z, bool scale) noexcept {
    if (is_nan(nu) || is_nan(z.real()) || is_nan(z.imag()) || is_inf(nu)) {
        return c64(Limits<f64>::quiet_nan(), Limits<f64>::quiet_nan());
    }
    if (z.real() == 0.0 && z.imag() == 0.0) {
        return c64(besselj(nu, 0.0), 0.0);
    }
    if (is_inf(z.real()) || is_inf(z.imag())) {
        return c64(0.0, 0.0);
    }
    if (keel::abs(nu) > kMaxOrder) {
        return c64(Limits<f64>::quiet_nan(), Limits<f64>::quiet_nan());
    }
    if (!scale && z.imag() == 0.0 && z.real() >= 0.0) {
        return c64(besselj(nu, z.real()), 0.0);
    }
    c64 rj{}, ry{};
    bessjy_c64_pair(nu, z, scale, rj, ry);
    return rj;
}

c64 bessely_c64(f64 nu, c64 z, bool scale) noexcept {
    if (is_nan(nu) || is_nan(z.real()) || is_nan(z.imag()) || is_inf(nu)) {
        return c64(Limits<f64>::quiet_nan(), Limits<f64>::quiet_nan());
    }
    if (z.real() == 0.0 && z.imag() == 0.0) {
        return c64(-Limits<f64>::infinity(), 0.0);
    }
    if (is_inf(z.real()) || is_inf(z.imag())) {
        return c64(0.0, 0.0);
    }
    if (keel::abs(nu) > kMaxOrder) {
        return c64(Limits<f64>::quiet_nan(), Limits<f64>::quiet_nan());
    }
    if (!scale && z.imag() == 0.0 && z.real() > 0.0) {
        return c64(bessely(nu, z.real()), 0.0);
    }
    c64 rj{}, ry{};
    bessjy_c64_pair(nu, z, scale, rj, ry);
    return ry;
}

c64 besseli_c64(f64 nu, c64 z, bool scale) noexcept {
    if (is_nan(nu) || is_nan(z.real()) || is_nan(z.imag()) || is_inf(nu)) {
        return c64(Limits<f64>::quiet_nan(), Limits<f64>::quiet_nan());
    }
    if (z.real() == 0.0 && z.imag() == 0.0) {
        return c64(besseli(nu, 0.0, scale), 0.0);
    }
    if (is_inf(z.real()) || is_inf(z.imag())) {
        return scale ? c64(0.0, 0.0) : c64(Limits<f64>::infinity(), 0.0);
    }
    if (keel::abs(nu) > kMaxOrder) {
        return c64(Limits<f64>::quiet_nan(), Limits<f64>::quiet_nan());
    }
    if (z.imag() == 0.0 && z.real() > 0.0) {
        return c64(besseli(nu, z.real(), scale), 0.0);
    }
    c64 ri{}, rk{};
    bessik_c64_pair(nu, z, scale, ri, rk);
    return ri;
}

c64 besselk_c64(f64 nu, c64 z, bool scale) noexcept {
    if (is_nan(nu) || is_nan(z.real()) || is_nan(z.imag()) || is_inf(nu)) {
        return c64(Limits<f64>::quiet_nan(), Limits<f64>::quiet_nan());
    }
    if (z.real() == 0.0 && z.imag() == 0.0) {
        return c64(Limits<f64>::infinity(), 0.0);
    }
    if (is_inf(z.real()) || is_inf(z.imag())) {
        return c64(0.0, 0.0);
    }
    if (keel::abs(nu) > kMaxOrder) {
        return c64(Limits<f64>::quiet_nan(), Limits<f64>::quiet_nan());
    }
    if (z.imag() == 0.0 && z.real() > 0.0) {
        return c64(besselk(nu, z.real(), scale), 0.0);
    }
    c64 ri{}, rk{};
    bessik_c64_pair(nu, z, scale, ri, rk);
    return rk;
}

c64 besselh_c64(f64 nu, c64 z, HankelKind kind, bool scale) noexcept {
    if (kind != HankelKind::First && kind != HankelKind::Second) {
        return c64(Limits<f64>::quiet_nan(), Limits<f64>::quiet_nan());
    }
    if (is_nan(nu) || is_nan(z.real()) || is_nan(z.imag()) || is_inf(nu)) {
        return c64(Limits<f64>::quiet_nan(), Limits<f64>::quiet_nan());
    }
    if (z.real() == 0.0 && z.imag() == 0.0) {
        const f64 j0 = besselj(nu, 0.0);
        if (is_nan(j0)) return c64(Limits<f64>::quiet_nan(), Limits<f64>::quiet_nan());
        return c64(j0, (kind == HankelKind::First) ? -Limits<f64>::infinity() : Limits<f64>::infinity());
    }
    if (is_inf(z.real()) || is_inf(z.imag())) {
        if (scale) return c64(0.0, 0.0);
        if (z.imag() == 0.0 ||
            (kind == HankelKind::First && z.imag() > 0.0) ||
            (kind == HankelKind::Second && z.imag() < 0.0)) {
            return c64(0.0, 0.0);
        }
        return c64(Limits<f64>::quiet_nan(), Limits<f64>::quiet_nan());
    }
    if (z.imag() == 0.0 && z.real() > 0.0) {
        return besselh(nu, z.real(), kind, scale);
    }
    if (keel::abs(nu) > kMaxOrder) {
        return c64(Limits<f64>::quiet_nan(), Limits<f64>::quiet_nan());
    }
    if (!scale) {
        c64 rj{}, ry{};
        bessjy_c64_pair(nu, z, false, rj, ry);
        return (kind == HankelKind::First) ? (rj + c64(0.0, 1.0) * ry)
                                           : (rj - c64(0.0, 1.0) * ry);
    }

    const bool upper_half = (z.imag() >= 0.0);
    const bool matching_half =
        (kind == HankelKind::First && upper_half) || (kind == HankelKind::Second && !upper_half);

    // Matching half-plane & |z| >= 4: evaluate via K_anu(-/+ iz) directly (exp(-/+ iz) cancels identically).
    if (matching_half && keel::abs(z) >= 4.0) {
        const f64 anu = keel::abs(nu);
        const c64 w = upper_half ? c64(z.imag(), -z.real()) : c64(-z.imag(), z.real());
        c64 ri_s{}, rk_s{};
        i32 ri_shift = 0, rk_shift = 0;
        bessik_c64_rhp_scaled(w, anu, ri_s, ri_shift, rk_s, rk_shift);
        const c64 k_scaled = combine_scaled_c64(rk_s, rk_shift, c64(0.0, 0.0));
        const c64 rot = exp_imag_pi_mult(-0.5 * anu);
        c64 h_anu = (kind == HankelKind::First)
            ? (c64(0.0, -2.0 / kPi) * rot * k_scaled)
            : (c64(0.0, 2.0 / kPi) * c64(rot.real(), -rot.imag()) * k_scaled);
        if (nu < 0.0) {
            h_anu *= exp_imag_pi_mult((kind == HankelKind::First) ? anu : -anu);
        }
        return h_anu;
    }

    // Opposite half-plane: bessjy_c64_pair(..., true) already scales by exp(-|Im(z)|) in log-space,
    // which matches |exp(-i*z)| (Im(z) < 0) and |exp(+i*z)| (Im(z) >= 0) without overflow.
    if (!matching_half) {
        c64 rj_sc{}, ry_sc{};
        bessjy_c64_pair(nu, z, true, rj_sc, ry_sc);
        const c64 h_sc = (kind == HankelKind::First) ? (rj_sc + c64(0.0, 1.0) * ry_sc)
                                                     : (rj_sc - c64(0.0, 1.0) * ry_sc);
        const c64 phase = (kind == HankelKind::First)
            ? c64(keel::cos(z.real()), -keel::sin(z.real()))
            : c64(keel::cos(z.real()), keel::sin(z.real()));
        return h_sc * phase;
    }

    // Matching half-plane with |z| < 4: |Im(z)| < 4 so exp(-/+ i*z) cannot overflow.
    c64 rj{}, ry{};
    bessjy_c64_pair(nu, z, false, rj, ry);
    const c64 h = (kind == HankelKind::First) ? (rj + c64(0.0, 1.0) * ry)
                                              : (rj - c64(0.0, 1.0) * ry);
    const c64 factor = (kind == HankelKind::First)
        ? keel::exp(c64(z.imag(), -z.real()))
        : keel::exp(c64(-z.imag(), z.real()));
    return h * factor;
}

// ============================================================================
// 6. Airy Functions
// ============================================================================

f64 airy(f64 x, AiryKind kind) noexcept {
    const u8 k = as<u8>(kind);
    if (is_nan(x) || k > 3u) return Limits<f64>::quiet_nan();

    if (is_inf(x)) {
        if (x > 0.0) {
            // Ai(+inf) = Ai'(+inf) = 0; Bi(+inf) = Bi'(+inf) = +inf
            return (k <= 1u) ? 0.0 : Limits<f64>::infinity();
        }
        // Ai(-inf) = Bi(-inf) = 0; Ai'(-inf), Bi'(-inf) oscillate with unbounded amplitude
        return (k == 0u || k == 2u) ? 0.0 : Limits<f64>::quiet_nan();
    }

    if (x == 0.0) {
        constexpr f64 kAi0 = 0.35502805388781723926;
        constexpr f64 kAip0 = -0.25881940379280679841;
        constexpr f64 kBi0 = 0.61492662744600073516;
        constexpr f64 kBip0 = 0.44828835735382635791;
        switch (kind) {
            case AiryKind::Ai: return kAi0;
            case AiryKind::AiPrime: return kAip0;
            case AiryKind::Bi: return kBi0;
            case AiryKind::BiPrime: return kBip0;
            default: return Limits<f64>::quiet_nan();
        }
    }

    constexpr f64 kInvSqrt3 = 0.577350269189625764509148780501957456;

    if (x > 0.0) {
        // For x > 110, zeta = (2/3)*x^(3/2) > 769: Ai, Ai' underflow to 0; Bi, Bi' overflow to +inf.
        if (x > 110.0) {
            return (k <= 1u) ? 0.0 : Limits<f64>::infinity();
        }
        const f64 zeta = (2.0 / 3.0) * x * keel::sqrt(x);
        const f64 sx3 = keel::sqrt(x / 3.0);
        if (kind == AiryKind::Ai) return keel::kInvPi * sx3 * besselk(1.0 / 3.0, zeta);
        if (kind == AiryKind::AiPrime) return -(x * kInvSqrt3) * keel::kInvPi * besselk(2.0 / 3.0, zeta);
        if (kind == AiryKind::Bi) return sx3 * (besseli(1.0 / 3.0, zeta) + besseli(-1.0 / 3.0, zeta));
        return (x * kInvSqrt3) * (besseli(2.0 / 3.0, zeta) + besseli(-2.0 / 3.0, zeta));
    }

    const f64 ax = -x;
    const f64 zeta = (2.0 / 3.0) * ax * keel::sqrt(ax);
    if (is_inf(zeta)) {
        return (k == 0u || k == 2u) ? 0.0 : Limits<f64>::quiet_nan();
    }
    const f64 sax = keel::sqrt(ax);
    if (kind == AiryKind::Ai) return (sax / 3.0) * (besselj(1.0 / 3.0, zeta) + besselj(-1.0 / 3.0, zeta));
    if (kind == AiryKind::AiPrime) return (ax / 3.0) * (besselj(2.0 / 3.0, zeta) - besselj(-2.0 / 3.0, zeta));
    if (kind == AiryKind::Bi) return (sax * kInvSqrt3) * (besselj(-1.0 / 3.0, zeta) - besselj(1.0 / 3.0, zeta));
    return (ax * kInvSqrt3) * (besselj(2.0 / 3.0, zeta) + besselj(-2.0 / 3.0, zeta));
}

f64 airy(f64 x, AiryKind kind, bool scale) noexcept {
    if (!scale) return airy(x, kind);
    const u8 k = as<u8>(kind);
    if (is_nan(x) || k > 3u) return Limits<f64>::quiet_nan();
    if (is_inf(x)) {
        if (x > 0.0) {
            if (k == 0u || k == 2u) return 0.0;
            return (k == 1u) ? -Limits<f64>::infinity() : Limits<f64>::infinity();
        }
        return (k == 0u || k == 2u) ? 0.0 : Limits<f64>::quiet_nan();
    }
    if (x <= 0.0) return airy(x, kind);

    constexpr f64 kInvSqrt3 = 0.577350269189625764509148780501957456;
    const f64 zeta = (2.0 / 3.0) * x * keel::sqrt(x);
    if (is_inf(zeta)) {
        if (k == 0u || k == 2u) return 0.0;
        return (k == 1u) ? -Limits<f64>::infinity() : Limits<f64>::infinity();
    }
    const f64 sx3 = keel::sqrt(x / 3.0);
    if (kind == AiryKind::Ai) return keel::kInvPi * sx3 * besselk(1.0 / 3.0, zeta, true);
    if (kind == AiryKind::AiPrime) return -(x * kInvSqrt3) * keel::kInvPi * besselk(2.0 / 3.0, zeta, true);
    if (kind == AiryKind::Bi) return sx3 * (besseli(1.0 / 3.0, zeta, true) + besseli(-1.0 / 3.0, zeta, true));
    return (x * kInvSqrt3) * (besseli(2.0 / 3.0, zeta, true) + besseli(-2.0 / 3.0, zeta, true));
}

c64 airy_c64(f64 x, AiryKind kind, bool scale) noexcept {
    const f64 val = airy(x, kind, scale);
    if (!scale || x >= 0.0 || is_nan(x) || is_inf(x) || (kind != AiryKind::Ai && kind != AiryKind::AiPrime)) {
        return c64(val, 0.0);
    }
    const f64 ax = -x;
    const f64 zeta = (2.0 / 3.0) * ax * keel::sqrt(ax);
    return c64(val * keel::cos(zeta), -val * keel::sin(zeta));
}

c64 airy_c64(c64 z, AiryKind kind, bool scale) noexcept {
    const u8 k = as<u8>(kind);
    if (k > 3u || is_nan(z.real()) || is_nan(z.imag())) {
        return c64(Limits<f64>::quiet_nan(), Limits<f64>::quiet_nan());
    }
    if (z.imag() == 0.0) {
        return airy_c64(z.real(), kind, scale);
    }
    if (is_inf(z.real()) || is_inf(z.imag())) {
        return c64(Limits<f64>::quiet_nan(), Limits<f64>::quiet_nan());
    }

    constexpr f64 kInvSqrt3 = 0.577350269189625764509148780501957456;

    if (z.real() >= 0.0) {
        const c64 sz = keel::sqrt(z);
        const c64 zeta = (2.0 / 3.0) * z * sz;
        const c64 sz3 = keel::sqrt(z / 3.0);
        if (kind == AiryKind::Ai) {
            return (keel::kInvPi * sz3) * besselk_c64(1.0 / 3.0, zeta, scale);
        }
        if (kind == AiryKind::AiPrime) {
            return -(z * kInvSqrt3) * keel::kInvPi * besselk_c64(2.0 / 3.0, zeta, scale);
        }
        if (kind == AiryKind::Bi) {
            return sz3 * (besseli_c64(1.0 / 3.0, zeta, scale) + besseli_c64(-1.0 / 3.0, zeta, scale));
        }
        return (z * kInvSqrt3) *
               (besseli_c64(2.0 / 3.0, zeta, scale) + besseli_c64(-2.0 / 3.0, zeta, scale));
    }

    // Re(z) < 0: Re(zeta) < 0 everywhere, so scaled J_{\pm nu}(zeta_neg) already carries exp(+Re(zeta)).
    const c64 az = -z;
    const c64 saz = keel::sqrt(az);
    const c64 zeta_neg = (2.0 / 3.0) * az * saz;
    const c64 sz = (z.imag() >= 0.0) ? c64(-saz.imag(), saz.real()) : c64(saz.imag(), -saz.real());
    const c64 zeta = (2.0 / 3.0) * z * sz;

    c64 val_s{};
    if (kind == AiryKind::Ai) {
        const c64 jp = besselj_c64(1.0 / 3.0, zeta_neg, true);
        const c64 jm = besselj_c64(-1.0 / 3.0, zeta_neg, true);
        val_s = (saz / 3.0) * (jp + jm);
    } else if (kind == AiryKind::AiPrime) {
        const c64 jp = besselj_c64(2.0 / 3.0, zeta_neg, true);
        const c64 jm = besselj_c64(-2.0 / 3.0, zeta_neg, true);
        val_s = (az / 3.0) * (jp - jm);
    } else if (kind == AiryKind::Bi) {
        const c64 jp = besselj_c64(1.0 / 3.0, zeta_neg, true);
        const c64 jm = besselj_c64(-1.0 / 3.0, zeta_neg, true);
        val_s = (saz * kInvSqrt3) * (jm - jp);
    } else {
        const c64 jp = besselj_c64(2.0 / 3.0, zeta_neg, true);
        const c64 jm = besselj_c64(-2.0 / 3.0, zeta_neg, true);
        val_s = (az * kInvSqrt3) * (jp + jm);
    }

    if (!scale) {
        return combine_scaled_c64(val_s, 0, c64(-zeta.real(), 0.0));
    }
    if (kind == AiryKind::Ai || kind == AiryKind::AiPrime) {
        return val_s * c64(keel::cos(zeta.imag()), keel::sin(zeta.imag()));
    }
    return val_s;
}

} // namespace stem::specfun
