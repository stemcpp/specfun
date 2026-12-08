#pragma once

#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"

namespace stem::specfun {

using keel::Allocator;
using keel::Array;
using keel::ArrayRef;
using keel::c64;
using keel::Error;
using keel::f32;
using keel::f64;
using keel::i32;
using keel::MatRef;
using keel::MutArrayRef;
using keel::MutMatRef;
using keel::Result;
using keel::u8;
using keel::u64;
using keel::usize;

// ============================================================================
// 1. Gamma, Digamma & Incomplete Gamma Functions
// ============================================================================

/// Complete gamma function Gamma(x). Non-positive integer poles return +Inf.
[[nodiscard]] f64 gamma(f64 x) noexcept;

/// Natural logarithm of |Gamma(x)|. Non-positive integer poles return +Inf.
[[nodiscard]] f64 gammaln(f64 x) noexcept;

/// Digamma function psi(x) = Gamma'(x) / Gamma(x).
[[nodiscard]] f64 psi(f64 x) noexcept;

/// Regularized lower incomplete gamma P(a, x) = (1 / Gamma(a)) * integral_0^x t^(a-1) e^-t dt.
[[nodiscard]] f64 gammainc(f64 x, f64 a) noexcept;

/// Regularized upper incomplete gamma Q(a, x) = 1 - P(a, x).
[[nodiscard]] f64 gammainc_upper(f64 x, f64 a) noexcept;

/// Inverse regularized lower incomplete gamma: solves gammainc(x, a) = p for x >= 0.
[[nodiscard]] f64 gammaincinv(f64 p, f64 a) noexcept;

// ============================================================================
// 2. Beta & Incomplete Beta Functions
// ============================================================================

/// Complete beta function B(z, w) = Gamma(z) * Gamma(w) / Gamma(z + w).
[[nodiscard]] f64 beta(f64 z, f64 w) noexcept;

/// Natural logarithm of |B(z, w)|.
[[nodiscard]] f64 betaln(f64 z, f64 w) noexcept;

/// Regularized incomplete beta I_x(a, b) = B(x; a, b) / B(a, b) for x in [0, 1], a > 0, b > 0.
[[nodiscard]] f64 betainc(f64 x, f64 a, f64 b) noexcept;

/// Inverse regularized incomplete beta: solves betainc(x, a, b) = p for x in [0, 1].
[[nodiscard]] f64 betaincinv(f64 p, f64 a, f64 b) noexcept;

// ============================================================================
// 3. Error Functions
// ============================================================================

/// Error function erf(x) = (2 / sqrt(pi)) * integral_0^x e^(-t^2) dt.
[[nodiscard]] f64 erf(f64 x) noexcept;

/// Complementary error function erfc(x) = 1 - erf(x).
[[nodiscard]] f64 erfc(f64 x) noexcept;

/// Scaled complementary error function erfcx(x) = exp(x^2) * erfc(x).
[[nodiscard]] f64 erfcx(f64 x) noexcept;

/// Inverse error function erfinv(y) for y in [-1, 1].
[[nodiscard]] f64 erfinv(f64 y) noexcept;

/// Inverse complementary error function erfcinv(y) for y in [0, 2].
[[nodiscard]] f64 erfcinv(f64 y) noexcept;

// ============================================================================
// 4. Exponential Integral
// ============================================================================

/// Exponential integral E_1(x) = integral_x^inf (e^-t / t) dt for x > 0.
[[nodiscard]] f64 expint(f64 x) noexcept;

// ============================================================================
// 5. Bessel, Modified Bessel & Hankel Functions
// ============================================================================

/// Bessel function of the first kind J_nu(x).
[[nodiscard]] f64 besselj(f64 nu, f64 x) noexcept;

/// Bessel function of the second kind (Neumann) Y_nu(x).
[[nodiscard]] f64 bessely(f64 nu, f64 x) noexcept;

/// Modified Bessel function of the first kind I_nu(x).
[[nodiscard]] f64 besseli(f64 nu, f64 x) noexcept;

/// Modified Bessel function of the second kind K_nu(x).
[[nodiscard]] f64 besselk(f64 nu, f64 x) noexcept;

enum class HankelKind : u8 {
    First = 1,
    Second = 2,
};

/// Hankel function H_nu^(k)(x) = J_nu(x) +/- i * Y_nu(x).
[[nodiscard]] c64 besselh(f64 nu, f64 x, HankelKind kind = HankelKind::First) noexcept;

// ============================================================================
// 6. Airy Functions
// ============================================================================

enum class AiryKind : u8 {
    Ai = 0,
    AiPrime = 1,
    Bi = 2,
    BiPrime = 3,
};

/// Airy function Ai(x), Ai'(x), Bi(x), or Bi'(x).
[[nodiscard]] f64 airy(f64 x, AiryKind kind = AiryKind::Ai) noexcept;

// ============================================================================
// 7. Associated Legendre Functions
// ============================================================================

/// Computes associated Legendre functions P_n^m(x) for m = 0..n (with Condon-Shortley phase)
/// into `out` (which must have size >= n + 1). Returns InvalidArgument if n < 0, |x| > 1, !is_finite(x), or out is too small.
[[nodiscard]] Error legendre(i32 n, f64 x, MutArrayRef<f64> out) noexcept;

// ============================================================================
// 8. Complete Elliptic Integrals & Jacobi Elliptic Functions
// ============================================================================

struct EllipKE {
    f64 k = 0.0;
    f64 e = 0.0;
};

/// Complete elliptic integrals of the first and second kinds K(m), E(m) for m in [0, 1].
[[nodiscard]] EllipKE ellipke(f64 m) noexcept;

struct EllipJ {
    f64 sn = 0.0;
    f64 cn = 0.0;
    f64 dn = 0.0;
};

/// Jacobi elliptic functions sn(u | m), cn(u | m), dn(u | m) for m in [0, 1].
[[nodiscard]] EllipJ ellipj(f64 u, f64 m) noexcept;

// ============================================================================
// 9. Marcum Q-Function
// ============================================================================

/// Generalized Marcum Q-function Q_m(a, b) for integer order m >= 1.
[[nodiscard]] f64 marcumq(f64 a, f64 b, i32 m = 1) noexcept;

// ============================================================================
// 10. Combinatorics & Number Theory
// ============================================================================

/// Exact double factorial n! (returns +Inf for n > 170).
[[nodiscard]] f64 factorial(u64 n) noexcept;

/// Maximum vector length supported by `perms_table` (11! = 39,916,800 rows).
inline constexpr usize kPermsMaxN = 11;

/// Exact unsigned 64-bit factorial n! (returns 1 for n <= 1, exact n! for 2 <= n <= 20, 0 if n > 20).
[[nodiscard]] constexpr u64 factorial_u64(usize n) noexcept {
    if (n > 20) return 0;
    u64 f = 1;
    for (usize i = 2; i <= n; ++i) {
        f *= keel::as<u64>(i);
    }
    return f;
}

/// Validates that all elements of `in` are finite non-negative integers and writes `n!` into `out`.
/// Returns `false` if `out.size() < in.size()` or any entry of `in` is not a finite non-negative integer.
[[nodiscard]] bool try_factorial_batch(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept;

/// Binomial coefficient C(n, k) as IEEE-754 double (returns 0 if k > n).
[[nodiscard]] f64 nchoosek(u64 n, u64 k) noexcept;

/// Computes exact `C(n, k)` row count in `usize`, returning `InvalidArgument` if `k > n` or
/// `Overflow` if the binomial coefficient exceeds `Limits<usize>::kMax`.
[[nodiscard]] Result<usize> nchoosek_row_count(usize n, usize k) noexcept;

/// Generates all k-combinations of `v` in lexicographic index order into column-major `out`
/// of shape `(C(v.size(), k) x k)` (for `k == 0`, requires `out.cols() == 0`).
[[nodiscard]] Error nchoosek_table(ArrayRef<f64> v, usize k, MutMatRef<f64> out,
                                 Allocator* scratch_alloc = nullptr);

/// Generates permutations of `v` in reverse lexicographic order into column-major `out`
/// of shape `(v.size()! x v.size())` (requires `v.size() <= kPermsMaxN`; if `v.empty()`, requires `out.cols() == 0`).
[[nodiscard]] Error perms_table(ArrayRef<f64> v, MutMatRef<f64> out,
                              Allocator* scratch_alloc = nullptr);

/// Deterministic trial-division / Miller-Rabin primality check for 64-bit unsigned integer.
[[nodiscard]] bool is_prime_u64(u64 n) noexcept;

/// Batch primality check on `f64` values into `u8` flags (`1` if finite non-negative integer <= 2^64-1 and prime, else `0`).
void is_prime_f64_batch(ArrayRef<f64> in, MutArrayRef<u8> out) noexcept;

/// Sieve of Eratosthenes returning all primes <= n in ascending order.
[[nodiscard]] Array<u64> primes_up_to(u64 n, Allocator* alloc = nullptr);

/// Prime factorization of n in ascending order with multiplicity (`InvalidArgument` if n == 0, empty if n == 1).
[[nodiscard]] Result<Array<u64>> factor_u64(u64 n, Allocator* alloc = nullptr);

/// Computes 0-based column permutation sorting columns of `a` stably by ascending nonzero count.
[[nodiscard]] Error colperm_order(MatRef<f64> a, MutArrayRef<usize> order_out,
                                Allocator* scratch_alloc = nullptr);

[[nodiscard]] Error colperm_order(MatRef<c64> a, MutArrayRef<usize> order_out,
                                Allocator* scratch_alloc = nullptr);

// ============================================================================
// 11. Batch / Vectorized Special Functions (f32 / f64, SIMD + multi-threaded)
// ============================================================================

template <typename T>
concept RealScalar = keel::IsSame<T, f32> || keel::IsSame<T, f64>;

namespace detail {

template <typename R>
struct ElemOfImpl {
    using Type = void;
};

template <typename T, usize N>
struct ElemOfImpl<T[N]> {
    using Type = keel::RemoveCv<T>;
};

template <typename R>
    requires(!keel::detail::kIsStridedMdRef<R>) &&
            requires(const R& r) {
                r.data();
                r.size();
            } && keel::IsPointer<decltype(keel::detail::declval<const R&>().data())>
struct ElemOfImpl<R> {
    using Type = keel::RemoveCv<keel::RemovePointer<decltype(keel::detail::declval<const R&>().data())>>;
};

template <typename R>
using ElemOf = typename ElemOfImpl<keel::RemoveCvRef<R>>::Type;

template <typename ExplicitT, typename Range>
using DeduceElem = keel::Conditional<keel::IsSame<ExplicitT, void>, ElemOf<Range>, ExplicitT>;

template <typename T>
inline constexpr bool kIsLvalueRef = false;

template <typename T>
inline constexpr bool kIsLvalueRef<T&> = true;

template <typename R, typename T>
concept ContiguousIn = RealScalar<T> && requires(const R& r) {
    requires keel::IsSame<ElemOf<R>, T>;
    ArrayRef<T>(r);
};

template <typename R, typename T>
concept ContiguousOut =
    RealScalar<T> && (kIsLvalueRef<R> || keel::IsSame<keel::RemoveCvRef<R>, MutArrayRef<T>>) &&
    requires(R&& r) {
        requires keel::IsSame<ElemOf<R>, T>;
        MutArrayRef<T>(keel::forward<R>(r));
    };

template <typename T>
struct UnarySpan {
    const T* in;
    T* out;
    usize n;
};

template <typename T, typename In, typename Out>
[[nodiscard]] constexpr UnarySpan<T> bind_unary(const In& in, Out&& out) noexcept {
    const ArrayRef<T> s_in(in);
    const MutArrayRef<T> s_out(keel::forward<Out>(out));
    KEEL_ASSERT(s_in.size() == s_out.size());
    return {s_in.data(), s_out.data(), s_in.size()};
}

} // namespace detail

template <RealScalar T>
void erf(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void erf(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    erf<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void erfc(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void erfc(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    erfc<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void erfcx(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void erfcx(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    erfcx<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void gamma(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void gamma(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    gamma<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void gammaln(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void gammaln(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    gammaln<S>(s.in, s.out, s.n);
}

extern template void erf<f32>(const f32*, f32*, usize) noexcept;
extern template void erf<f64>(const f64*, f64*, usize) noexcept;
extern template void erfc<f32>(const f32*, f32*, usize) noexcept;
extern template void erfc<f64>(const f64*, f64*, usize) noexcept;
extern template void erfcx<f32>(const f32*, f32*, usize) noexcept;
extern template void erfcx<f64>(const f64*, f64*, usize) noexcept;
extern template void gamma<f32>(const f32*, f32*, usize) noexcept;
extern template void gamma<f64>(const f64*, f64*, usize) noexcept;
extern template void gammaln<f32>(const f32*, f32*, usize) noexcept;
extern template void gammaln<f64>(const f64*, f64*, usize) noexcept;

} // namespace stem::specfun
