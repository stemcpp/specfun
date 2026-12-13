#include "keel/core.h"
#include "keel/format.h"
#include "keel/fs.h"
#include "keel/math.h"
#include "keel/string.h"
#include "stem/specfun.h"

namespace {

static_assert(stem::specfun::detail::ContiguousIn<keel::Array<keel::f64>&, keel::f64>);
static_assert(stem::specfun::detail::ContiguousOut<keel::Array<keel::f64>&, keel::f64>);
static_assert(stem::specfun::detail::ContiguousOut<keel::MutArrayRef<keel::f64>, keel::f64>);
static_assert(!stem::specfun::detail::ContiguousOut<const keel::Array<keel::f64>&, keel::f64>);
static_assert(!stem::specfun::detail::ContiguousOut<keel::Array<keel::f64>, keel::f64>);
static_assert(!stem::specfun::detail::ContiguousOut<keel::ArrayRef<keel::f64>, keel::f64>);

keel::i32 g_failed = 0;

void check(bool cond, const char* expr, keel::i32 line) {
    if (!cond) {
        keel::eprintln("FAIL [line {}]: {}", line, expr);
        ++g_failed;
    }
}

void check_near(keel::f64 got, keel::f64 expected, keel::f64 tol, const char* expr, keel::i32 line) {
    const keel::f64 diff = keel::abs(got - expected);
    if (keel::is_nan(got) || diff > tol) {
        keel::eprintln("FAIL [line {}]: {} (got {}, expected {}, diff {} > tol {})",
                       line, expr, got, expected, diff, tol);
        ++g_failed;
    }
}

#define CHECK(cond) check((cond), #cond, __LINE__)
#define CHECK_NEAR(got, expected, tol) check_near((got), (expected), (tol), #got " ~= " #expected, __LINE__)

void test_gamma_beta() {
    // Poles & special values.
    CHECK(keel::is_inf(stem::specfun::gamma(0.0)) && stem::specfun::gamma(0.0) > 0.0);
    CHECK(keel::is_inf(stem::specfun::gamma(-3.0)) && stem::specfun::gamma(-3.0) > 0.0);
    CHECK(keel::is_inf(stem::specfun::gamma(-keel::Limits<keel::f64>::infinity())));
    CHECK(stem::specfun::gamma(1.0) == 1.0);
    CHECK(stem::specfun::gamma(6.0) == 120.0);
    CHECK(stem::specfun::gammaln(1.0) == 0.0);
    CHECK(stem::specfun::gammaln(2.0) == 0.0);

    // Cross-check against keel::tgamma / keel::lgamma across positive and negative values.
    const keel::f64 xs[] = {-100.5, -10.25, -3.5, -1.25, -0.5, 0.1, 0.5, 1.5, 2.7, 5.2, 12.3, 50.0, 150.0};
    for (keel::f64 x : xs) {
        const keel::f64 ref_g = keel::tgamma(x);
        const keel::f64 ref_lg = keel::lgamma(x);
        CHECK_NEAR(stem::specfun::gamma(x), ref_g, 1e-12 * keel::max(1.0, keel::abs(ref_g)));
        CHECK_NEAR(stem::specfun::gammaln(x), ref_lg, 1e-12 * keel::max(1.0, keel::abs(ref_lg)));
    }

    // Digamma psi (including large negative non-integers).
    CHECK(keel::is_inf(stem::specfun::psi(0.0)) && stem::specfun::psi(0.0) < 0.0);
    CHECK(keel::is_nan(stem::specfun::psi(-2.0)));
    CHECK_NEAR(stem::specfun::psi(1.0), -0.57721566490153286, 1e-13);
    CHECK_NEAR(stem::specfun::psi(0.5), -1.9635100260214235, 1e-13);
    CHECK_NEAR(stem::specfun::psi(10.0), 2.2517525890667211, 1e-13);
    CHECK_NEAR(stem::specfun::psi(-100.5), 4.615124601338064, 1e-12);

    // Beta & betaln.
    CHECK_NEAR(stem::specfun::beta(2.0, 3.0), 1.0 / 12.0, 1e-14);
    CHECK_NEAR(stem::specfun::betaln(10.0, 20.0), keel::lgamma(10.0) + keel::lgamma(20.0) - keel::lgamma(30.0), 1e-12);

    // Incomplete gamma & inverse (including large a and extreme tails).
    CHECK_NEAR(stem::specfun::gammainc(1.0, 1.0), 1.0 - keel::exp(-1.0), 1e-14);
    CHECK_NEAR(stem::specfun::gammainc_upper(1.0, 1.0), keel::exp(-1.0), 1e-14);
    CHECK_NEAR(stem::specfun::gammainc(0.0, 2.0), 0.0, 1e-15);
    CHECK_NEAR(stem::specfun::gammainc(50.0, 2.0), 1.0, 1e-12);
    CHECK_NEAR(stem::specfun::gammainc(9950.0, 10000.0), 0.30941788486118255, 1e-11);
    CHECK_NEAR(stem::specfun::gammainc_upper(9950.0, 10000.0), 0.6905821151388174, 1e-11);
    CHECK_NEAR(stem::specfun::gammainc(stem::specfun::gammaincinv(0.73, 3.5), 3.5), 0.73, 1e-12);
    CHECK_NEAR(stem::specfun::gammainc(stem::specfun::gammaincinv(0.01, 0.05), 0.05), 0.01, 1e-12);
    const keel::f64 p_hi = 1.0 - 1e-10;
    CHECK_NEAR(stem::specfun::gammainc_upper(stem::specfun::gammaincinv(p_hi, 5.0), 5.0), 1.0 - p_hi, 1e-22);

    // Incomplete beta & inverse (including large a, b and extreme tails).
    CHECK_NEAR(stem::specfun::betainc(0.3, 2.0, 5.0) + stem::specfun::betainc(0.7, 5.0, 2.0), 1.0, 1e-13);
    CHECK_NEAR(stem::specfun::betainc(0.5, 1.0, 1.0), 0.5, 1e-14);
    CHECK_NEAR(stem::specfun::betainc(0.505, 5000.0, 5000.0), 0.8413447463710382, 1e-12);
    CHECK_NEAR(stem::specfun::betainc(stem::specfun::betaincinv(0.27, 2.5, 4.0), 2.5, 4.0), 0.27, 1e-12);
    CHECK_NEAR(stem::specfun::betainc(stem::specfun::betaincinv(1e-10, 0.2, 5.0), 0.2, 5.0), 1e-10, 1e-22);
    CHECK_NEAR(stem::specfun::betainc(stem::specfun::betaincinv(1.0 - 1e-6, 3.0, 0.5), 3.0, 0.5), 1.0 - 1e-6, 1e-10);
    CHECK_NEAR(stem::specfun::betainc(stem::specfun::betaincinv(p_hi, 0.5, 3.0), 0.5, 3.0), p_hi, 1e-14);
}

void test_erf_and_expint() {
    const keel::f64 xs[] = {-20.0, -5.0, -1.5, -0.3, 0.0, 0.25, 0.46875, 1.0, 3.5, 5.0, 10.0, 25.0};
    for (keel::f64 x : xs) {
        CHECK_NEAR(stem::specfun::erf(x), keel::erf(x), 1e-14);
        CHECK_NEAR(stem::specfun::erfc(x), keel::erfc(x), 1e-14 * keel::max(1.0, keel::erfc(x)));
    }
    CHECK_NEAR(stem::specfun::erfcx(0.0), 1.0, 1e-14);
    CHECK_NEAR(stem::specfun::erfcx(1.0), keel::exp(1.0) * keel::erfc(1.0), 1e-14);
    CHECK_NEAR(stem::specfun::erfcx(50.0), 1.0 / (50.0 * keel::sqrt(keel::kPi)), 1e-5);
    CHECK_NEAR(stem::specfun::erfcx(1e6), 1.0 / (1e6 * keel::sqrt(keel::kPi)), 1e-18);

    // Inverse erf / erfc.
    const keel::f64 ys[] = {-0.99, -0.7, -0.1, 0.0, 0.3, 0.99};
    for (keel::f64 y : ys) {
        CHECK_NEAR(stem::specfun::erf(stem::specfun::erfinv(y)), y, 1e-13);
    }
    CHECK_NEAR(stem::specfun::erfc(stem::specfun::erfcinv(1e-12)), 1e-12, 1e-24);
    CHECK_NEAR(stem::specfun::erfc(stem::specfun::erfcinv(1.999999)), 1.999999, 1e-13);

    // Expint E1.
    CHECK(keel::is_inf(stem::specfun::expint(0.0)));
    CHECK_NEAR(stem::specfun::expint(0.5), 0.5597735947761608, 1e-13);
    CHECK_NEAR(stem::specfun::expint(1.0), 0.21938393439552027, 1e-13);
    CHECK_NEAR(stem::specfun::expint(5.0), 0.0011482955912753257, 1e-14);

    // Batch SIMD erf / erfc / gammaln (f64 & f32 across threshold + tail)
    constexpr keel::usize kBatchN = 5011;
    keel::Array<keel::f64> bx64, by_erf64, by_erfc64, by_gln64;
    keel::Array<keel::f32> bx32, by_erf32, by_erfc32;
    bx64.resize(kBatchN);
    by_erf64.resize(kBatchN);
    by_erfc64.resize(kBatchN);
    by_gln64.resize(kBatchN);
    bx32.resize(kBatchN);
    by_erf32.resize(kBatchN);
    by_erfc32.resize(kBatchN);
    for (keel::usize i = 0; i < kBatchN; ++i) {
        const keel::f64 v = -8.0 + 16.0 * (keel::as<keel::f64>(i) / keel::as<keel::f64>(kBatchN - 1));
        bx64[i] = v;
        bx32[i] = keel::as<keel::f32>(v);
    }
    stem::specfun::erf(bx64, by_erf64);
    stem::specfun::erfc(bx64, by_erfc64);
    stem::specfun::erf<keel::f32>(bx32, by_erf32);
    stem::specfun::erfc(bx32, keel::MutArrayRef<keel::f32>(by_erfc32).slice(0, kBatchN));
    keel::f64 c_in[4] = {0.5, 1.0, 1.5, 2.0};
    keel::f64 c_out[4]{};
    stem::specfun::gammaln(c_in, c_out);
    CHECK_NEAR(c_out[1], 0.0, 1e-14);
    CHECK_NEAR(c_out[3], 0.0, 1e-14);
    bool batch64_ok = true;
    bool batch32_ok = true;
    for (keel::usize i = 0; i < kBatchN; ++i) {
        const keel::f64 ref_erf = stem::specfun::erf(bx64[i]);
        const keel::f64 ref_erfc = stem::specfun::erfc(bx64[i]);
        if (keel::abs(by_erf64[i] - ref_erf) > 1e-14) batch64_ok = false;
        if (keel::abs(by_erfc64[i] - ref_erfc) > 1e-14 * keel::max(1.0, ref_erfc)) batch64_ok = false;
        if (keel::abs(by_erf32[i] - keel::as<keel::f32>(ref_erf)) > 5e-5f) batch32_ok = false;
        if (keel::abs(by_erfc32[i] - keel::as<keel::f32>(ref_erfc)) > 2e-4f * keel::max(1.0f, keel::as<keel::f32>(ref_erfc)) + 1e-6f) batch32_ok = false;
    }
    CHECK(batch64_ok);
    CHECK(batch32_ok);
}

void test_bessel_and_airy() {
    struct BesselRef {
        keel::f64 nu;
        keel::f64 x;
        keel::f64 j;
        keel::f64 y;
        keel::f64 i;
        keel::f64 k;
    };
    const BesselRef refs[] = {
        {0.0, 1.0, 0.76519768655796661, 0.088256964215676997, 1.2660658777520084, 0.42102443824070834},
        {1.0, 2.0, 0.57672480775687363, -0.1070324315409375, 1.5906368546373291, 0.13986588181652246},
        {2.0, 5.0, 0.04656511627775229, 0.3676628826055246, 17.505614966624236, 0.0053089437122234599},
        {0.5, 1.5, 0.64983807475374822, -0.0460831658930973, 1.3871617204034772, 0.2283350522282655},
        {1.0 / 3.0, 2.5, 0.19832093341860585, 0.46145947419129091, 3.1743242297241974, 0.063542537454733372},
        {2.5, 10.0, 0.19665848358181753, -0.16417847961494103, 2028.5127573919356, 2.3931325864627893e-05},
        {5.0, 15.0, 0.13045613456502958, 0.16717271575940015, 144572.01120063406, 2.1878261369258221e-07},
    };
    for (const BesselRef& r : refs) {
        CHECK_NEAR(stem::specfun::besselj(r.nu, r.x), r.j, 1e-11 * keel::max(1.0, keel::abs(r.j)));
        CHECK_NEAR(stem::specfun::bessely(r.nu, r.x), r.y, 1e-11 * keel::max(1.0, keel::abs(r.y)));
        CHECK_NEAR(stem::specfun::besseli(r.nu, r.x), r.i, 1e-11 * keel::max(1.0, keel::abs(r.i)));
        CHECK_NEAR(stem::specfun::besselk(r.nu, r.x), r.k, 1e-11 * keel::max(1.0, keel::abs(r.k)));
    }
    // Negative orders & negative x parity + large-x / large-order stability.
    CHECK_NEAR(stem::specfun::besselj(-1.0, 2.0), -stem::specfun::besselj(1.0, 2.0), 1e-14);
    CHECK_NEAR(stem::specfun::besselj(1.0, -2.0), -stem::specfun::besselj(1.0, 2.0), 1e-14);
    CHECK_NEAR(stem::specfun::besseli(-1.0, 2.0), stem::specfun::besseli(1.0, 2.0), 1e-14);
    CHECK_NEAR(stem::specfun::besselk(-2.5, 1.5), stem::specfun::besselk(2.5, 1.5), 1e-14);
    CHECK(keel::is_inf(stem::specfun::besseli(0.0, 800.0)) && stem::specfun::besseli(0.0, 800.0) > 0.0);
    CHECK(stem::specfun::besselk(0.0, 800.0) == 0.0);
    CHECK_NEAR(stem::specfun::besselk(500.0, 720.0), 4.635255517368995e-242, 1e-252);
    CHECK_NEAR(stem::specfun::besseli(100.0, 700.0), 1.2176413667079262e299, 1e289);
    CHECK(stem::specfun::besselj(200.0, 1.0) == 0.0);
    CHECK_NEAR(stem::specfun::besselj(-100.5, 2.5), 5.491299152659355e146, 1e136);

    // Hankel.
    const keel::c64 h1 = stem::specfun::besselh(0.0, 1.0, stem::specfun::HankelKind::First);
    const keel::c64 h2 = stem::specfun::besselh(0.0, 1.0, stem::specfun::HankelKind::Second);
    CHECK_NEAR(h1.real(), 0.7651976865579666, 1e-13);
    CHECK_NEAR(h1.imag(), 0.08825696421567696, 1e-13);
    CHECK_NEAR(h2.imag(), -h1.imag(), 1e-14);

    // Airy at x = 0, x = 1, x = -2, large positive x, and +/-Inf.
    using stem::specfun::AiryKind;
    CHECK_NEAR(stem::specfun::airy(0.0, AiryKind::Ai), 0.35502805388781724, 1e-14);
    CHECK_NEAR(stem::specfun::airy(0.0, AiryKind::AiPrime), -0.25881940379280680, 1e-14);
    CHECK_NEAR(stem::specfun::airy(0.0, AiryKind::Bi), 0.61492662744600074, 1e-14);
    CHECK_NEAR(stem::specfun::airy(0.0, AiryKind::BiPrime), 0.44828835735382636, 1e-14);
    CHECK_NEAR(stem::specfun::airy(1.0, AiryKind::Ai), 0.13529241631288141, 1e-12);
    CHECK_NEAR(stem::specfun::airy(1.0, AiryKind::AiPrime), -0.15914744129679321, 1e-12);
    CHECK_NEAR(stem::specfun::airy(1.0, AiryKind::Bi), 1.2074235949528713, 1e-12);
    CHECK_NEAR(stem::specfun::airy(-2.0, AiryKind::Ai), 0.22740742820168557, 1e-12);
    CHECK_NEAR(stem::specfun::airy(-2.0, AiryKind::AiPrime), 0.6182590207416910, 1e-12);
    CHECK(stem::specfun::airy(105.0, AiryKind::Ai) >= 0.0 && stem::specfun::airy(105.0, AiryKind::Ai) < 1e-300);
    CHECK(stem::specfun::airy(105.0, AiryKind::AiPrime) <= 0.0 && stem::specfun::airy(105.0, AiryKind::AiPrime) > -1e-300);
    CHECK(stem::specfun::airy(110.0, AiryKind::Ai) == 0.0);
    CHECK(stem::specfun::airy(110.0, AiryKind::AiPrime) == 0.0);
    CHECK(keel::is_inf(stem::specfun::airy(105.0, AiryKind::Bi)) && stem::specfun::airy(105.0, AiryKind::Bi) > 0.0);
    CHECK(keel::is_inf(stem::specfun::airy(105.0, AiryKind::BiPrime)) && stem::specfun::airy(105.0, AiryKind::BiPrime) > 0.0);
    const keel::f64 inf = keel::Limits<keel::f64>::infinity();
    CHECK(stem::specfun::airy(inf, AiryKind::Ai) == 0.0);
    CHECK(stem::specfun::airy(inf, AiryKind::AiPrime) == 0.0);
    CHECK(keel::is_inf(stem::specfun::airy(inf, AiryKind::Bi)));
    CHECK(keel::is_inf(stem::specfun::airy(inf, AiryKind::BiPrime)));
    CHECK(stem::specfun::airy(-inf, AiryKind::Ai) == 0.0);
    CHECK(keel::is_nan(stem::specfun::airy(-inf, AiryKind::AiPrime)));
    CHECK(stem::specfun::airy(-inf, AiryKind::Bi) == 0.0);
    CHECK(keel::is_nan(stem::specfun::airy(-inf, AiryKind::BiPrime)));

    // Wronskian Ai(x)*Bi'(x) - Ai'(x)*Bi(x) = 1/pi.
    const keel::f64 w_pos = stem::specfun::airy(2.5, AiryKind::Ai) * stem::specfun::airy(2.5, AiryKind::BiPrime) - stem::specfun::airy(2.5, AiryKind::AiPrime) * stem::specfun::airy(2.5, AiryKind::Bi);
    const keel::f64 w_neg = stem::specfun::airy(-3.5, AiryKind::Ai) * stem::specfun::airy(-3.5, AiryKind::BiPrime) - stem::specfun::airy(-3.5, AiryKind::AiPrime) * stem::specfun::airy(-3.5, AiryKind::Bi);
    CHECK_NEAR(w_pos, 1.0 / keel::kPi, 1e-11);
    CHECK_NEAR(w_neg, 1.0 / keel::kPi, 1e-11);
}

void test_legendre_ellip_marcum_comb() {
    // Associated Legendre P_2^m(0.5): P_2^0 = -0.125, P_2^1 = -3*0.5*sqrt(0.75), P_2^2 = 3*0.75 = 2.25.
    keel::f64 p[3] = {0.0, 0.0, 0.0};
    CHECK(!stem::specfun::legendre(-1, 0.5, keel::MutArrayRef<keel::f64>(p, 3)).is_ok());
    CHECK(!stem::specfun::legendre(2, 0.5, keel::MutArrayRef<keel::f64>(p, 2)).is_ok());
    CHECK(stem::specfun::legendre(2, 0.5, keel::MutArrayRef<keel::f64>(p, 3)).is_ok());
    CHECK_NEAR(p[0], -0.125, 1e-14);
    CHECK_NEAR(p[1], -1.5 * keel::sqrt(0.75), 1e-14);
    CHECK_NEAR(p[2], 2.25, 1e-14);
    // Out-of-domain |x| > 1 returns InvalidArgument.
    CHECK(stem::specfun::legendre(2, 1.5, keel::MutArrayRef<keel::f64>(p, 3)).code == keel::ErrorCode::InvalidArgument);

    // EllipKE.
    const stem::specfun::EllipKE ke0 = stem::specfun::ellipke(0.0);
    CHECK_NEAR(ke0.k, 0.5 * keel::kPi, 1e-14);
    CHECK_NEAR(ke0.e, 0.5 * keel::kPi, 1e-14);
    const stem::specfun::EllipKE ke5 = stem::specfun::ellipke(0.5);
    CHECK_NEAR(ke5.k, 1.8540746773013719, 1e-14);
    CHECK_NEAR(ke5.e, 1.3506438810476755, 1e-14);

    // EllipJ identities: sn^2 + cn^2 == 1, dn^2 + m*sn^2 == 1.
    const stem::specfun::EllipJ ej = stem::specfun::ellipj(0.7, 0.4);
    CHECK_NEAR(ej.sn * ej.sn + ej.cn * ej.cn, 1.0, 1e-14);
    CHECK_NEAR(ej.dn * ej.dn + 0.4 * ej.sn * ej.sn, 1.0, 1e-14);

    // Marcum Q across small, moderate, large, and deep-tail arguments.
    CHECK_NEAR(stem::specfun::marcumq(0.0, 2.0, 1), keel::exp(-2.0), 1e-14);
    CHECK_NEAR(stem::specfun::marcumq(2.0, 0.0, 1), 1.0, 1e-14);
    CHECK_NEAR(stem::specfun::marcumq(1.0, 1.0, 1), 0.73287980379682027, 1e-13);
    CHECK_NEAR(stem::specfun::marcumq(20.0, 20.0, 1), 0.50997667814096959, 1e-12);
    CHECK_NEAR(stem::specfun::marcumq(50.0, 50.0, 5), 0.53585877230456702, 1e-12);
    CHECK_NEAR(stem::specfun::marcumq(50.0, 70.0, 1), 3.2594057967498268e-89, 1e-99);
    CHECK_NEAR(stem::specfun::marcumq(500.0, 505.0, 3), 2.9414098812390249e-07, 1e-17);
    CHECK_NEAR(stem::specfun::marcumq(1000.0, 1000.0, 1), 0.50019947116514463, 1e-11);
    CHECK_NEAR(stem::specfun::marcumq(100.0, 90.0, 10), 1.0, 1e-14);

    // Combinatorics & number theory (including 64-bit Miller-Rabin primality).
    CHECK(stem::specfun::factorial(0) == 1.0);
    CHECK(stem::specfun::factorial(10) == 3628800.0);
    CHECK(keel::is_inf(stem::specfun::factorial(171)));
    CHECK(stem::specfun::nchoosek(10, 3) == 120.0);
    CHECK(stem::specfun::nchoosek(5, 6) == 0.0);
    CHECK(keel::is_inf(stem::specfun::nchoosek(2000, 1000)));
    CHECK(stem::specfun::is_prime_u64(2));
    CHECK(!stem::specfun::is_prime_u64(1));
    CHECK(stem::specfun::is_prime_u64(104729));
    CHECK(!stem::specfun::is_prime_u64(104727));
    CHECK(stem::specfun::is_prime_u64(18446744073709551557ULL));  // largest 64-bit prime
    CHECK(!stem::specfun::is_prime_u64(18446744073709551555ULL)); // composite near 2^64
    CHECK(!stem::specfun::is_prime_u64(341550071728321ULL));      // strong pseudoprime to first 7 primes
    auto ps = stem::specfun::primes_up_to(30);
    CHECK(ps.size() == 10 && ps[0] == 2 && ps[9] == 29);
    auto fs = stem::specfun::factor_u64(360);
    CHECK(fs.is_ok() && fs->size() == 6 && (*fs)[0] == 2 && (*fs)[3] == 3 && (*fs)[5] == 5);
    CHECK(stem::specfun::factor_u64(0).is_err());
    auto fs1 = stem::specfun::factor_u64(1);
    CHECK(fs1.is_ok() && fs1->empty());

    // factorial_u64 (constexpr & boundary)
    static_assert(stem::specfun::factorial_u64(0) == 1ULL);
    static_assert(stem::specfun::factorial_u64(1) == 1ULL);
    static_assert(stem::specfun::factorial_u64(5) == 120ULL);
    static_assert(stem::specfun::factorial_u64(20) == 2432902008176640000ULL);
    static_assert(stem::specfun::factorial_u64(21) == 0ULL);
    CHECK(stem::specfun::factorial_u64(11) == 39916800ULL);
    CHECK(stem::specfun::factorial_u64(100) == 0ULL);

    // try_factorial_batch
    {
        const keel::f64 fin[4] = {0.0, 5.0, 10.0, 171.0};
        keel::f64 fout[4] = {};
        CHECK(stem::specfun::try_factorial_batch({fin, 4}, {fout, 4}));
        CHECK(fout[0] == 1.0 && fout[1] == 120.0 && fout[2] == 3628800.0 && keel::is_inf(fout[3]));
        CHECK(!stem::specfun::try_factorial_batch({fin, 4}, {fout, 3}));
        const keel::f64 bad_neg[2] = {1.0, -1.0};
        const keel::f64 bad_frac[2] = {1.0, 2.5};
        const keel::f64 bad_nan[2] = {1.0, keel::kNaN};
        const keel::f64 bad_inf[2] = {1.0, keel::kInf};
        CHECK(!stem::specfun::try_factorial_batch({bad_neg, 2}, {fout, 2}));
        CHECK(!stem::specfun::try_factorial_batch({bad_frac, 2}, {fout, 2}));
        CHECK(!stem::specfun::try_factorial_batch({bad_nan, 2}, {fout, 2}));
        CHECK(!stem::specfun::try_factorial_batch({bad_inf, 2}, {fout, 2}));
    }

    // is_prime_f64_batch
    {
        const keel::f64 pin[9] = {-3.0, 0.0, 1.0, 2.0, 2.5, 17.0, 104727.0, 104729.0, keel::kInf};
        keel::u8 pout[9] = {};
        stem::specfun::is_prime_f64_batch({pin, 9}, {pout, 9});
        CHECK(pout[0] == 0 && pout[1] == 0 && pout[2] == 0 && pout[3] == 1 && pout[4] == 0);
        CHECK(pout[5] == 1 && pout[6] == 0 && pout[7] == 1 && pout[8] == 0);
        // 2^64 (out of u64 range) must safely produce 0 without UB
        const keel::f64 p264[1] = {18446744073709551616.0};
        keel::u8 p264_out[1] = {1};
        stem::specfun::is_prime_f64_batch({p264, 1}, {p264_out, 1});
        CHECK(p264_out[0] == 0);
    }

    // perms_table
    {
        CHECK(stem::specfun::perms_table({}, keel::MutMatRef<keel::f64>{}).is_ok());
        const keel::f64 v1[1] = {7.0};
        keel::f64 p1[1] = {};
        CHECK(stem::specfun::perms_table({v1, 1}, keel::MutMatRef<keel::f64>(p1, 1, 1)).is_ok());
        CHECK(p1[0] == 7.0);

        const keel::f64 v3[3] = {1.0, 3.0, 2.0};
        keel::f64 p3[6 * 3] = {};
        keel::MutMatRef<keel::f64> p3_ref(p3, 6, 3);
        CHECK(stem::specfun::perms_table({v3, 3}, p3_ref).is_ok());
        const keel::f64 expected[6][3] = {
            {3.0, 2.0, 1.0}, {3.0, 1.0, 2.0}, {2.0, 3.0, 1.0},
            {2.0, 1.0, 3.0}, {1.0, 3.0, 2.0}, {1.0, 2.0, 3.0},
        };
        for (keel::usize r = 0; r < 6; ++r) {
            for (keel::usize c = 0; c < 3; ++c) {
                CHECK(p3_ref(r, c) == expected[r][c]);
            }
        }
        // Wrong shape or > kPermsMaxN rejected
        CHECK(!stem::specfun::perms_table({v3, 3}, keel::MutMatRef<keel::f64>(p3, 5, 3)).is_ok());
        keel::f64 v12[12] = {};
        CHECK(!stem::specfun::perms_table({v12, 12}, keel::MutMatRef<keel::f64>{}).is_ok());
    }

    // nchoosek_row_count & nchoosek_table
    {
        auto rc0 = stem::specfun::nchoosek_row_count(10, 0);
        CHECK(rc0.is_ok() && *rc0 == 1);
        auto rc1 = stem::specfun::nchoosek_row_count(10, 3);
        CHECK(rc1.is_ok() && *rc1 == 120);
        auto rc2 = stem::specfun::nchoosek_row_count(62, 31);
        CHECK(rc2.is_ok() && *rc2 == 465428353255261088ULL);
        auto rc_bad = stem::specfun::nchoosek_row_count(3, 5);
        CHECK(rc_bad.is_err() && rc_bad.error().code == keel::ErrorCode::InvalidArgument);
        auto rc_ovf = stem::specfun::nchoosek_row_count(100, 50);
        CHECK(rc_ovf.is_err() && rc_ovf.error().code == keel::ErrorCode::Overflow);

        const keel::f64 cv[4] = {10.0, 20.0, 30.0, 40.0};
        CHECK(stem::specfun::nchoosek_table({cv, 4}, 0, keel::MutMatRef<keel::f64>{}).is_ok());
        keel::f64 c_out[6 * 2] = {};
        keel::MutMatRef<keel::f64> c_ref(c_out, 6, 2);
        CHECK(stem::specfun::nchoosek_table({cv, 4}, 2, c_ref).is_ok());
        const keel::f64 c_exp[6][2] = {
            {10.0, 20.0}, {10.0, 30.0}, {10.0, 40.0},
            {20.0, 30.0}, {20.0, 40.0}, {30.0, 40.0},
        };
        for (keel::usize r = 0; r < 6; ++r) {
            for (keel::usize c = 0; c < 2; ++c) {
                CHECK(c_ref(r, c) == c_exp[r][c]);
            }
        }
        CHECK(!stem::specfun::nchoosek_table({cv, 4}, 5, c_ref).is_ok());
        CHECK(!stem::specfun::nchoosek_table({cv, 4}, 2, keel::MutMatRef<keel::f64>(c_out, 5, 2)).is_ok());
    }

    // colperm_order (f64 & c64, including stable tie-breaking)
    {
        // Column-major 3x4: col0 nnz=2, col1 nnz=1, col2 nnz=2, col3 nnz=0
        const keel::f64 mf[12] = {
            1.0, 0.0, 2.0,
            0.0, 5.0, 0.0,
            3.0, 4.0, 0.0,
            0.0, 0.0, 0.0,
        };
        keel::usize order[4] = {};
        CHECK(stem::specfun::colperm_order(keel::MatRef<keel::f64>(mf, 3, 4), {order, 4}).is_ok());
        CHECK(order[0] == 3 && order[1] == 1 && order[2] == 0 && order[3] == 2);

        // Complex 2x3: col0 nnz=2, col1 nnz=1 (pure imag), col2 nnz=1 (real)
        const keel::c64 mc[6] = {
            {1.0, 0.0}, {0.0, 2.0},
            {0.0, 0.0}, {0.0, -3.0},
            {4.0, 0.0}, {0.0, 0.0},
        };
        keel::usize corder[3] = {};
        CHECK(stem::specfun::colperm_order(keel::MatRef<keel::c64>(mc, 2, 3), {corder, 3}).is_ok());
        CHECK(corder[0] == 1 && corder[1] == 2 && corder[2] == 0);

        CHECK(stem::specfun::colperm_order(keel::MatRef<keel::f64>{}, {}).is_ok());
        CHECK(!stem::specfun::colperm_order(keel::MatRef<keel::f64>(mf, 3, 4), {order, 3}).is_ok());
    }

    // symrcm_order (f64 & c64)
    {
        const keel::f64 tri[25] = {
            1, 1, 0, 0, 0,
            1, 1, 1, 0, 0,
            0, 1, 1, 1, 0,
            0, 0, 1, 1, 1,
            0, 0, 0, 1, 1,
        };
        keel::usize ord5[5] = {};
        CHECK(stem::specfun::symrcm_order(keel::MatRef<keel::f64>(tri, 5, 5), {ord5, 5}).is_ok());
        CHECK(ord5[0] == 4 && ord5[1] == 3 && ord5[2] == 2 && ord5[3] == 1 && ord5[4] == 0);

        const keel::c64 dc[16] = {
            {1,0}, {1,0}, {0,0}, {0,0},
            {0,1}, {1,0}, {0,0}, {0,0},
            {0,0}, {0,0}, {1,0}, {0,2},
            {0,0}, {0,0}, {1,0}, {1,0},
        };
        keel::usize ord4[4] = {};
        CHECK(stem::specfun::symrcm_order(keel::MatRef<keel::c64>(dc, 4, 4), {ord4, 4}).is_ok());
        CHECK(ord4[0] == 1 && ord4[1] == 0 && ord4[2] == 3 && ord4[3] == 2);

        CHECK(stem::specfun::symrcm_order(keel::MatRef<keel::f64>{}, {}).is_ok());
        CHECK(!stem::specfun::symrcm_order(keel::MatRef<keel::f64>(tri, 4, 5), {ord5, 5}).is_ok());
    }

    // gcd_broadcast / ext_gcd_broadcast / lcm_broadcast
    {
        const keel::f64 ga[2] = {12.0, -8.0};
        const keel::f64 gb[1] = {18.0};
        keel::f64 gg[2] = {}, gu[2] = {}, gv[2] = {}, gl[2] = {};
        const keel::usize d2[2] = {1u, 2u};
        const keel::usize d1[2] = {1u, 1u};
        CHECK(stem::specfun::gcd_broadcast(ga, {d2, 2u}, gb, {d1, 2u}, gg, {d2, 2u}).is_ok());
        CHECK(gg[0] == 6.0 && gg[1] == 2.0);
        CHECK(stem::specfun::ext_gcd_broadcast(ga, {d2, 2u}, gb, {d1, 2u}, gg, gu, gv, {d2, 2u}).is_ok());
        CHECK(gg[0] == 6.0 && (ga[0] * gu[0] + gb[0] * gv[0] == gg[0]));
        CHECK(gg[1] == 2.0 && (ga[1] * gu[1] + gb[0] * gv[1] == gg[1]));
        CHECK(stem::specfun::lcm_broadcast(ga, {d2, 2u}, gb, {d1, 2u}, gl, {d2, 2u}).is_ok());
        CHECK(gl[0] == 36.0 && gl[1] == 72.0);

        const keel::f64 bad_f[1] = {2.5};
        CHECK(!stem::specfun::gcd_broadcast(bad_f, {d1, 2u}, gb, {d1, 2u}, gg, {d1, 2u}).is_ok());

        const keel::i32 ia[2] = {12, -18};
        const keel::i32 ib[2] = {18, 24};
        keel::i32 ig[2] = {}, iu[2] = {}, iv[2] = {}, il[2] = {};
        CHECK(stem::specfun::ext_gcd_broadcast(ia, {d2, 2u}, ib, {d2, 2u}, ig, iu, iv, {d2, 2u}).is_ok());
        CHECK(ig[0] == 6 && ia[0] * iu[0] + ib[0] * iv[0] == ig[0]);
        CHECK(ig[1] == 6 && ia[1] * iu[1] + ib[1] * iv[1] == ig[1]);
        CHECK(stem::specfun::lcm_broadcast(ia, {d2, 2u}, ib, {d2, 2u}, il, {d2, 2u}).is_ok());
        CHECK(il[0] == 36 && il[1] == 72);
    }
}

void test_extracted_special_and_variants() {
    // heaviside
    CHECK(stem::specfun::heaviside(-3.5) == 0.0);
    CHECK(stem::specfun::heaviside(0.0) == 0.5);
    CHECK(stem::specfun::heaviside(2.25) == 1.0);
    CHECK(keel::is_nan(stem::specfun::heaviside(keel::kNaN)));

    // sinint & cosint
    CHECK(stem::specfun::sinint(0.0) == 0.0);
    CHECK_NEAR(stem::specfun::sinint(keel::kInf), keel::kHalfPi, 1e-15);
    CHECK_NEAR(stem::specfun::sinint(-keel::kInf), -keel::kHalfPi, 1e-15);
    CHECK_NEAR(stem::specfun::sinint(2.0), 1.6054129768026948, 1e-13);
    CHECK_NEAR(stem::specfun::sinint(-6.0), -1.424687551280507, 1e-13);

    CHECK(keel::is_inf(stem::specfun::cosint_real(0.0)) && stem::specfun::cosint_real(0.0) < 0.0);
    CHECK(stem::specfun::cosint_real(keel::kInf) == 0.0);
    CHECK(keel::is_nan(stem::specfun::cosint_real(-1.0)));
    CHECK_NEAR(stem::specfun::cosint_real(2.0), 0.42298082877486499, 1e-13);
    CHECK_NEAR(stem::specfun::cosint_real(6.0), -0.068057243893247, 1e-13);
    const keel::c64 ci_neg = stem::specfun::cosint(-2.0);
    CHECK_NEAR(ci_neg.real(), 0.42298082877486499, 1e-13);
    CHECK_NEAR(ci_neg.imag(), keel::kPi, 1e-14);
    const keel::f64 ci_pos_in[2] = {1.0, 2.0};
    const keel::f64 ci_neg_in[2] = {2.0, -2.0};
    CHECK(!stem::specfun::cosint_has_negative({ci_pos_in, 2u}));
    CHECK(stem::specfun::cosint_has_negative({ci_neg_in, 2u}));
    keel::f64 ci_r_out[2] = {};
    keel::c64 ci_c_out[2] = {};
    stem::specfun::cosint_real_batch({ci_pos_in, 2u}, {ci_r_out, 2u});
    stem::specfun::cosint_c64_batch({ci_neg_in, 2u}, {ci_c_out, 2u});
    CHECK_NEAR(ci_r_out[1], 0.42298082877486499, 1e-13);
    CHECK_NEAR(ci_c_out[1].imag(), keel::kPi, 1e-14);

    // lambertw
    CHECK(stem::specfun::lambertw(0.0) == 0.0);
    CHECK_NEAR(stem::specfun::lambertw(1.0), 0.56714329040978384, 1e-14);
    CHECK_NEAR(stem::specfun::lambertw(-1.0 / keel::exp(1.0)), -1.0, 1e-13);
    CHECK_NEAR(stem::specfun::lambertw(-1, -0.2), -2.5426413577735265, 1e-13);
    CHECK(keel::is_nan(stem::specfun::lambertw(0, -0.5)));
    CHECK(keel::is_nan(stem::specfun::lambertw(1, 1.0)));

    // polygamma psi(k, x), scaled gammainc, upper inverses
    CHECK_NEAR(stem::specfun::psi(0, 1.0), -0.57721566490153286, 1e-13);
    CHECK_NEAR(stem::specfun::psi(1, 1.0), keel::kPi * keel::kPi / 6.0, 1e-11);
    CHECK_NEAR(stem::specfun::psi(2, 1.0), -2.4041138063191886, 1e-10);
    CHECK(keel::is_inf(stem::specfun::psi(1, 0.0)) && stem::specfun::psi(1, 0.0) > 0.0);

    CHECK_NEAR(stem::specfun::gammainc_scaledlower(2.0, 3.0), 1.791792074197988, 1e-12);
    CHECK_NEAR(stem::specfun::gammainc_scaledupper(2.0, 3.0), 3.75, 1e-12);
    CHECK_NEAR(stem::specfun::gammainc_upper(stem::specfun::gammaincinv_upper(1e-8, 3.5), 3.5), 1e-8, 1e-18);
    CHECK_NEAR(stem::specfun::betainc_upper(0.3, 2.0, 5.0) + stem::specfun::betainc(0.3, 2.0, 5.0), 1.0, 1e-14);
    CHECK_NEAR(stem::specfun::betainc_upper(stem::specfun::betaincinv_upper(1e-8, 2.5, 4.0), 2.5, 4.0), 1e-8, 1e-18);

    // scaled Bessel / Airy & Legendre normalized modes & tol elliptic
    CHECK_NEAR(stem::specfun::besseli(0.0, 10.0, true), 0.127833337163429, 1e-12);
    CHECK_NEAR(stem::specfun::besselk(0.0, 10.0, true), 0.391631934436599, 1e-12);
    CHECK(keel::is_finite(stem::specfun::besseli(0.0, 1000.0, true)) && stem::specfun::besseli(0.0, 1000.0, true) > 0.0);
    CHECK(keel::is_finite(stem::specfun::besselk(0.0, 1000.0, true)) && stem::specfun::besselk(0.0, 1000.0, true) > 0.0);
    const keel::c64 hs = stem::specfun::besselh(0.0, 2.0, stem::specfun::HankelKind::First, true);
    CHECK_NEAR(hs.real(), 0.370911846383140, 1e-12);
    CHECK_NEAR(hs.imag(), -0.415974530986934, 1e-12);

    CHECK_NEAR(stem::specfun::airy(5.0, stem::specfun::AiryKind::Ai, true), 0.187002118935943, 1e-12);
    CHECK_NEAR(stem::specfun::airy(5.0, stem::specfun::AiryKind::AiPrime, true), -0.427035544351945, 1e-12);
    CHECK_NEAR(stem::specfun::airy(5.0, stem::specfun::AiryKind::Bi, true), 0.381108531088878, 1e-12);
    CHECK_NEAR(stem::specfun::airy(5.0, stem::specfun::AiryKind::BiPrime, true), 0.831878259124803, 1e-12);
    const keel::c64 a_neg = stem::specfun::airy_c64(-2.0, stem::specfun::AiryKind::Ai, true);
    CHECK_NEAR(a_neg.real(), -0.070416026307649, 1e-11);
    CHECK_NEAR(a_neg.imag(), -0.216230713915358, 1e-11);

    keel::f64 lp[3] = {};
    CHECK(stem::specfun::legendre(2, 0.5, stem::specfun::LegendreNorm::Sch, {lp, 3u}).is_ok());
    CHECK_NEAR(lp[0], -0.125, 1e-14);
    CHECK_NEAR(lp[1], 0.75, 1e-14);
    CHECK_NEAR(lp[2], 0.649519052838329, 1e-13);
    CHECK(stem::specfun::legendre(2, 0.5, stem::specfun::LegendreNorm::Norm, {lp, 3u}).is_ok());
    CHECK_NEAR(lp[0], -0.19764235376052372, 1e-13);
    CHECK_NEAR(lp[1], 0.8385254915624211, 1e-13);
    CHECK_NEAR(lp[2], 0.7261843774138907, 1e-13);

    const stem::specfun::EllipKE ke_tol = stem::specfun::ellipke(0.5, 1e-12);
    CHECK_NEAR(ke_tol.k, 1.8540746773013719, 1e-11);
    const stem::specfun::EllipJ ej_tol = stem::specfun::ellipj(0.7, 0.4, 1e-12);
    CHECK_NEAR(ej_tol.sn * ej_tol.sn + ej_tol.cn * ej_tol.cn, 1.0, 1e-11);
}

bool write_f64_file(keel::StringRef dir, keel::StringRef name, keel::ArrayRef<keel::f64> data) {
    keel::String path = keel::format("{}/{}", dir, name);
    keel::ArrayRef<keel::u8> bv(reinterpret_cast<const keel::u8*>(data.data()), data.size() * sizeof(keel::f64));
    return keel::fs_write_file(path, bv).is_ok();
}

keel::i32 dump_reference(keel::StringRef dir) {
    // 1. Gamma / gammaln / psi grid
    {
        const keel::f64 xs[] = {-100.5, -10.25, -3.5, -0.5, -0.01, 0.01, 0.25, 0.5, 1.0, 1.5, 2.0, 5.5, 12.0, 50.0, 145.0, 170.5};
        keel::Array<keel::f64> g_out, lg_out, psi_out;
        for (keel::f64 x : xs) {
            g_out.push_back(stem::specfun::gamma(x));
            lg_out.push_back(stem::specfun::gammaln(x));
            psi_out.push_back(stem::specfun::psi(x));
        }
        if (!write_f64_file(dir, "gamma.bin", g_out)) return 2;
        if (!write_f64_file(dir, "gammaln.bin", lg_out)) return 2;
        if (!write_f64_file(dir, "psi.bin", psi_out)) return 2;
    }

    // 2. Beta / betaln / gammainc / gammainc_upper / gammaincinv / betainc / betaincinv
    {
        const keel::f64 b_pairs[][2] = {{0.5, 0.5}, {1.0, 1.0}, {2.5, 4.5}, {10.0, 20.0}, {100.0, 150.0}};
        keel::Array<keel::f64> b_out, bl_out;
        for (const auto& p : b_pairs) {
            b_out.push_back(stem::specfun::beta(p[0], p[1]));
            bl_out.push_back(stem::specfun::betaln(p[0], p[1]));
        }
        if (!write_f64_file(dir, "beta.bin", b_out)) return 2;
        if (!write_f64_file(dir, "betaln.bin", bl_out)) return 2;

        const keel::f64 gi_cases[][2] = {
            {0.01, 0.1}, {0.5, 0.5}, {1.0, 1.0}, {2.5, 3.0}, {10.0, 5.0},
            {100.0, 100.0}, {490.0, 500.0}, {9950.0, 10000.0}, {10050.0, 10000.0},
        };
        keel::Array<keel::f64> gil_out, giu_out;
        for (const auto& c : gi_cases) {
            gil_out.push_back(stem::specfun::gammainc(c[0], c[1]));
            giu_out.push_back(stem::specfun::gammainc_upper(c[0], c[1]));
        }
        if (!write_f64_file(dir, "gammainc.bin", gil_out)) return 2;
        if (!write_f64_file(dir, "gammainc_upper.bin", giu_out)) return 2;

        const keel::f64 ginv_cases[][2] = {
            {1e-10, 0.05}, {0.01, 0.2}, {0.5, 0.5}, {0.73, 3.5}, {0.999999, 5.0},
            {1.0 - 1e-10, 5.0}, {0.25, 100.0}, {0.8, 1000.0},
        };
        keel::Array<keel::f64> ginv_out;
        for (const auto& c : ginv_cases) ginv_out.push_back(stem::specfun::gammaincinv(c[0], c[1]));
        if (!write_f64_file(dir, "gammaincinv.bin", ginv_out)) return 2;

        const keel::f64 bi_cases[][3] = {
            {0.1, 0.2, 0.3}, {0.3, 2.0, 5.0}, {0.7, 5.0, 2.0}, {0.5, 10.0, 10.0},
            {0.99, 0.5, 0.5}, {0.505, 5000.0, 5000.0}, {0.2, 50.0, 200.0},
        };
        keel::Array<keel::f64> bi_out;
        for (const auto& c : bi_cases) bi_out.push_back(stem::specfun::betainc(c[0], c[1], c[2]));
        if (!write_f64_file(dir, "betainc.bin", bi_out)) return 2;

        const keel::f64 binv_cases[][3] = {
            {1e-10, 0.2, 5.0}, {0.05, 0.5, 0.5}, {0.27, 2.5, 4.0},
            {0.9, 10.0, 3.0}, {1.0 - 1e-10, 0.5, 3.0}, {0.5, 100.0, 200.0},
        };
        keel::Array<keel::f64> binv_out;
        for (const auto& c : binv_cases) binv_out.push_back(stem::specfun::betaincinv(c[0], c[1], c[2]));
        if (!write_f64_file(dir, "betaincinv.bin", binv_out)) return 2;
    }

    // 3. Error functions & expint
    {
        const keel::f64 exs[] = {-20.0, -5.0, -1.5, -0.3, 0.0, 0.25, 0.46875, 1.0, 3.5, 5.0, 10.0, 25.0};
        keel::Array<keel::f64> erf_o, erfc_o, erfcx_o;
        for (keel::f64 x : exs) {
            erf_o.push_back(stem::specfun::erf(x));
            erfc_o.push_back(stem::specfun::erfc(x));
            erfcx_o.push_back(stem::specfun::erfcx(x));
        }
        erfcx_o.push_back(stem::specfun::erfcx(100.0));
        erfcx_o.push_back(stem::specfun::erfcx(1e6));
        if (!write_f64_file(dir, "erf.bin", erf_o)) return 2;
        if (!write_f64_file(dir, "erfc.bin", erfc_o)) return 2;
        if (!write_f64_file(dir, "erfcx.bin", erfcx_o)) return 2;

        const keel::f64 ei_ys[] = {-0.999999, -0.7, -0.1, 0.0, 0.3, 0.999999};
        keel::Array<keel::f64> erfinv_o;
        for (keel::f64 y : ei_ys) erfinv_o.push_back(stem::specfun::erfinv(y));
        if (!write_f64_file(dir, "erfinv.bin", erfinv_o)) return 2;

        const keel::f64 eci_ys[] = {1e-12, 1e-6, 0.1, 0.5, 1.0, 1.5, 1.999999};
        keel::Array<keel::f64> erfcinv_o;
        for (keel::f64 y : eci_ys) erfcinv_o.push_back(stem::specfun::erfcinv(y));
        if (!write_f64_file(dir, "erfcinv.bin", erfcinv_o)) return 2;

        const keel::f64 exp_xs[] = {1e-12, 1e-3, 0.25, 0.5, 1.0, 1.001, 2.5, 10.0, 50.0, 100.0, 500.0};
        keel::Array<keel::f64> expint_o;
        for (keel::f64 x : exp_xs) expint_o.push_back(stem::specfun::expint(x));
        if (!write_f64_file(dir, "expint.bin", expint_o)) return 2;
    }

    // 4. Bessel J, Y, I, K, H & Airy
    {
        const keel::f64 b_cases[][2] = {
            {0.0, 0.1}, {0.0, 1.0}, {0.0, 10.0}, {0.0, 50.0},
            {1.0, 0.5}, {1.0, 2.0}, {2.0, 5.0}, {0.5, 1.5},
            {1.0 / 3.0, 2.5}, {2.5, 10.0}, {5.0, 15.0}, {25.0, 20.0},
            {-0.5, 1.5}, {-2.3, 4.0}, {-10.5, 3.0}, {-100.5, 2.5},
            {100.0, 50.0}, {100.0, 700.0}, {500.0, 720.0}, {0.0, 800.0},
        };
        keel::Array<keel::f64> bj_o, by_o, bi_o, bk_o;
        for (const auto& c : b_cases) {
            bj_o.push_back(stem::specfun::besselj(c[0], c[1]));
            by_o.push_back(stem::specfun::bessely(c[0], c[1]));
            bi_o.push_back(stem::specfun::besseli(c[0], c[1]));
            bk_o.push_back(stem::specfun::besselk(c[0], c[1]));
        }
        if (!write_f64_file(dir, "besselj.bin", bj_o)) return 2;
        if (!write_f64_file(dir, "bessely.bin", by_o)) return 2;
        if (!write_f64_file(dir, "besseli.bin", bi_o)) return 2;
        if (!write_f64_file(dir, "besselk.bin", bk_o)) return 2;

        const keel::f64 a_xs[] = {-20.0, -5.0, -2.0, -0.5, 0.0, 0.5, 1.0, 2.5, 10.0, 50.0, 100.0};
        const stem::specfun::AiryKind kinds[4] = {
            stem::specfun::AiryKind::Ai, stem::specfun::AiryKind::AiPrime,
            stem::specfun::AiryKind::Bi, stem::specfun::AiryKind::BiPrime
        };
        keel::Array<keel::f64> airy_o;
        for (keel::f64 x : a_xs) {
            for (stem::specfun::AiryKind k : kinds) {
                airy_o.push_back(stem::specfun::airy(x, k));
            }
        }
        if (!write_f64_file(dir, "airy.bin", airy_o)) return 2;
    }

    // 5. Legendre, EllipKE, EllipJ, MarcumQ
    {
        keel::Array<keel::f64> leg_o;
        keel::f64 buf[8];
        const keel::f64 lxs[] = {-0.9, -0.3, 0.0, 0.5, 1.0};
        for (keel::f64 x : lxs) {
            keel::discard(stem::specfun::legendre(5, x, keel::MutArrayRef<keel::f64>(buf, 6)));
            for (keel::i32 m = 0; m <= 5; ++m) leg_o.push_back(buf[m]);
        }
        if (!write_f64_file(dir, "legendre.bin", leg_o)) return 2;

        const keel::f64 ems[] = {0.0, 1e-6, 0.1, 0.5, 0.9, 0.9999, 1.0 - 1e-10};
        keel::Array<keel::f64> ke_o;
        for (keel::f64 m : ems) {
            const auto r = stem::specfun::ellipke(m);
            ke_o.push_back(r.k);
            ke_o.push_back(r.e);
        }
        if (!write_f64_file(dir, "ellipke.bin", ke_o)) return 2;

        const keel::f64 ej_cases[][2] = {{-2.5, 0.3}, {0.0, 0.5}, {0.7, 0.4}, {2.0, 0.9}, {5.0, 0.999}, {1.5, 0.0}, {1.5, 1.0}};
        keel::Array<keel::f64> ej_o;
        for (const auto& c : ej_cases) {
            const auto r = stem::specfun::ellipj(c[0], c[1]);
            ej_o.push_back(r.sn);
            ej_o.push_back(r.cn);
            ej_o.push_back(r.dn);
        }
        if (!write_f64_file(dir, "ellipj.bin", ej_o)) return 2;

        const keel::f64 mq_cases[][3] = {
            {0.0, 2.0, 1.0}, {0.0, 5.0, 4.0}, {2.0, 0.0, 1.0},
            {1.0, 1.0, 1.0}, {2.0, 3.0, 1.0}, {3.0, 2.0, 3.0},
            {10.0, 10.0, 1.0}, {20.0, 20.0, 1.0}, {50.0, 50.0, 5.0},
            {50.0, 70.0, 1.0}, {50.0, 35.0, 3.0}, {100.0, 90.0, 10.0},
            {500.0, 505.0, 3.0}, {1000.0, 1000.0, 1.0},
        };
        keel::Array<keel::f64> mq_o;
        for (const auto& c : mq_cases) {
            mq_o.push_back(stem::specfun::marcumq(c[0], c[1], keel::as<keel::i32>(c[2])));
        }
        if (!write_f64_file(dir, "marcumq.bin", mq_o)) return 2;
    }

    return 0;
}

void test_complex_bessel_airy_expint_and_tables() {
    // expint_c64 on negative real axis: E_1(-1) = -Ei(1) - i*pi
    const keel::c64 e_neg = stem::specfun::expint_c64(keel::c64(-1.0, 0.0));
    CHECK_NEAR(e_neg.real(), -1.8951178163559368, 1e-11);
    CHECK_NEAR(e_neg.imag(), -keel::kPi, 1e-12);

    // Complex Bessel Wronskians across all 4 quadrants and negative order.
    const keel::c64 zs[4] = {
        keel::c64(1.5, 0.7), keel::c64(-1.5, 0.7), keel::c64(-1.5, -0.7), keel::c64(1.5, -0.7)
    };
    const keel::f64 nus[3] = {0.5, 1.3, -0.7};
    for (keel::f64 nu : nus) {
        for (const keel::c64 z : zs) {
            const keel::c64 j0 = stem::specfun::besselj_c64(nu, z);
            const keel::c64 j1 = stem::specfun::besselj_c64(nu + 1.0, z);
            const keel::c64 y0 = stem::specfun::bessely_c64(nu, z);
            const keel::c64 y1 = stem::specfun::bessely_c64(nu + 1.0, z);
            const keel::c64 w_jy = j0 * y1 - j1 * y0;
            const keel::c64 exp_jy = keel::c64(-2.0, 0.0) / (keel::kPi * z);
            CHECK_NEAR(keel::abs(w_jy - exp_jy), 0.0, 1e-10);

            const keel::c64 i0 = stem::specfun::besseli_c64(nu, z);
            const keel::c64 i1 = stem::specfun::besseli_c64(nu + 1.0, z);
            const keel::c64 k0 = stem::specfun::besselk_c64(nu, z);
            const keel::c64 k1 = stem::specfun::besselk_c64(nu + 1.0, z);
            const keel::c64 w_ik = i0 * k1 + i1 * k0;
            const keel::c64 exp_ik = keel::c64(1.0, 0.0) / z;
            CHECK_NEAR(keel::abs(w_ik - exp_ik), 0.0, 1e-10);

            // Scaling checks.
            const keel::c64 j0_sc = stem::specfun::besselj_c64(nu, z, true);
            CHECK_NEAR(keel::abs(j0_sc - j0 * keel::exp(-keel::abs(z.imag()))), 0.0, 1e-11);
            const keel::c64 i0_sc = stem::specfun::besseli_c64(nu, z, true);
            CHECK_NEAR(keel::abs(i0_sc - i0 * keel::exp(-keel::abs(z.real()))), 0.0, 1e-11);
            const keel::c64 k0_sc = stem::specfun::besselk_c64(nu, z, true);
            CHECK_NEAR(keel::abs(k0_sc - k0 * keel::exp(z)), 0.0, 1e-11);
            const keel::c64 h1 = stem::specfun::besselh_c64(nu, z, stem::specfun::HankelKind::First, false);
            const keel::c64 h1_sc = stem::specfun::besselh_c64(nu, z, stem::specfun::HankelKind::First, true);
            CHECK_NEAR(keel::abs(h1_sc - h1 * keel::exp(keel::c64(0.0, -1.0) * z)), 0.0, 1e-10);
            const keel::c64 h2 = stem::specfun::besselh_c64(nu, z, stem::specfun::HankelKind::Second, false);
            const keel::c64 h2_sc = stem::specfun::besselh_c64(nu, z, stem::specfun::HankelKind::Second, true);
            CHECK_NEAR(keel::abs(h2_sc - h2 * keel::exp(keel::c64(0.0, 1.0) * z)), 0.0, 1e-10);
        }
    }

    // Large |Im(z)| scaled Hankel must stay finite without Inf*0 = NaN overflow.
    const keel::c64 h1_pos_inf = stem::specfun::besselh_c64(
        -0.5, keel::c64(1.0, 1000.0), stem::specfun::HankelKind::First, true);
    const keel::c64 h1_neg_inf = stem::specfun::besselh_c64(
        -0.5, keel::c64(1.0, -1000.0), stem::specfun::HankelKind::First, true);
    CHECK(keel::is_finite(h1_pos_inf.real()) && keel::is_finite(h1_pos_inf.imag()));
    CHECK(keel::is_finite(h1_neg_inf.real()) && keel::is_finite(h1_neg_inf.imag()));

    // besselh_c64 at z == 0 returns J_nu(0) -/+ i*Inf.
    const keel::c64 h1_zero = stem::specfun::besselh_c64(0.0, keel::c64(0.0, 0.0), stem::specfun::HankelKind::First);
    CHECK_NEAR(h1_zero.real(), 1.0, 1e-14);
    CHECK(keel::is_inf(h1_zero.imag()) && h1_zero.imag() < 0.0);

    // Complex Airy Wronskian Ai(z)*Bi'(z) - Ai'(z)*Bi(z) == 1/pi across RHP and LHP.
    for (const keel::c64 z : zs) {
        const keel::c64 ai = stem::specfun::airy_c64(z, stem::specfun::AiryKind::Ai);
        const keel::c64 aip = stem::specfun::airy_c64(z, stem::specfun::AiryKind::AiPrime);
        const keel::c64 bi = stem::specfun::airy_c64(z, stem::specfun::AiryKind::Bi);
        const keel::c64 bip = stem::specfun::airy_c64(z, stem::specfun::AiryKind::BiPrime);
        const keel::c64 wr = ai * bip - aip * bi;
        CHECK_NEAR(keel::abs(wr - keel::c64(keel::kInvPi, 0.0)), 0.0, 1e-11);

        const keel::c64 zeta = (2.0 / 3.0) * z * keel::sqrt(z);
        const keel::c64 ai_sc = stem::specfun::airy_c64(z, stem::specfun::AiryKind::Ai, true);
        const keel::c64 bi_sc = stem::specfun::airy_c64(z, stem::specfun::AiryKind::Bi, true);
        CHECK_NEAR(keel::abs(ai_sc - ai * keel::exp(zeta)), 0.0, 1e-10);
        CHECK_NEAR(keel::abs(bi_sc - bi * keel::exp(-keel::abs(zeta.real()))), 0.0, 1e-10);
    }

    // Combinatorial index tables.
    keel::Array<keel::usize> comb_idx(12);
    CHECK(stem::specfun::nchoosek_index_table(4, 2, keel::MutMatRef<keel::usize>(comb_idx.as_mut_ref(), 6, 2)).is_ok());
    CHECK(comb_idx[0] == 0 && comb_idx[6] == 1);
    CHECK(comb_idx[5] == 2 && comb_idx[11] == 3);

    keel::Array<keel::usize> perm_idx(18);
    CHECK(stem::specfun::perms_index_table(3, keel::MutMatRef<keel::usize>(perm_idx.as_mut_ref(), 6, 3)).is_ok());
    CHECK(perm_idx[0] == 2 && perm_idx[6] == 1 && perm_idx[12] == 0);
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && keel::StringRef(argv[1]) == "--dump-ref") {
        return dump_reference(keel::StringRef(argv[2]));
    }

    test_gamma_beta();
    test_erf_and_expint();
    test_bessel_and_airy();
    test_legendre_ellip_marcum_comb();
    test_extracted_special_and_variants();
    test_complex_bessel_airy_expint_and_tables();

    if (g_failed != 0) {
        keel::eprintln("test_specfun: {} failure(s)", g_failed);
        return 1;
    }
    keel::println("test_specfun: all tests passed");
    return 0;
}
