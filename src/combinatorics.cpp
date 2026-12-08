#include "stem/specfun.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/math.h"

using namespace keel;

namespace stem::specfun {

namespace {

// Exact 64-bit modular multiplication (a * b) % m without overflow or 128-bit compiler extensions.
u64 mul_mod_u64(u64 a, u64 b, u64 m) noexcept {
    u64 res = 0;
    a %= m;
    while (b > 0) {
        if ((b & 1ULL) != 0ULL) {
            res = (res >= m - a) ? (res - (m - a)) : (res + a);
        }
        a = (a >= m - a) ? (a - (m - a)) : (a + a);
        b >>= 1;
    }
    return res;
}

u64 pow_mod_u64(u64 base, u64 exp, u64 mod) noexcept {
    u64 res = 1;
    base %= mod;
    while (exp > 0) {
        if ((exp & 1ULL) != 0ULL) {
            res = mul_mod_u64(res, base, mod);
        }
        base = mul_mod_u64(base, base, mod);
        exp >>= 1;
    }
    return res;
}

template <typename ElemT, typename IsNonZero>
Error colperm_order_impl(MatRef<ElemT> a, MutArrayRef<usize> order_out, Allocator* scratch_alloc,
                         IsNonZero is_nz) {
    const usize cols = a.cols();
    if (order_out.size() < cols) return ErrorCode::InvalidArgument;
    if (cols == 0) return Error::ok();

    const usize rows = a.rows();
    ArenaTemp scratch = get_scratch(scratch_alloc);
    struct ColCount {
        usize col_index;
        usize nnz;
    };
    Array<ColCount> counts(scratch.allocator());
    counts.reserve(cols);

    for (usize c = 0; c < cols; ++c) {
        const ArrayRef<ElemT> col = a.col(c);
        usize nnz = 0;
        for (usize r = 0; r < rows; ++r) {
            if (is_nz(col[r])) ++nnz;
        }
        counts.push_back(ColCount{c, nnz});
    }

    keel::stable_sort(counts, [](const ColCount& lhs, const ColCount& rhs) noexcept {
        return lhs.nnz < rhs.nnz;
    }, scratch.allocator());

    for (usize i = 0; i < cols; ++i) {
        order_out[i] = counts[i].col_index;
    }
    return Error::ok();
}

} // namespace

f64 factorial(u64 n) noexcept {
    if (n > 170) return Limits<f64>::infinity();
    f64 r = 1.0;
    for (u64 i = 2; i <= n; ++i) r *= as<f64>(i);
    return r;
}

bool try_factorial_batch(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept {
    if (out.size() < in.size()) return false;
    for (usize i = 0; i < in.size(); ++i) {
        const f64 v = in[i];
        if (!is_finite(v) || v < 0.0 || v != keel::floor(v)) {
            return false;
        }
        out[i] = (v > 170.0) ? kInf : factorial(as<u64>(v));
    }
    return true;
}

f64 nchoosek(u64 n, u64 k) noexcept {
    if (k > n) return 0.0;
    const u64 kk = (k > n - k) ? (n - k) : k;
    if (kk == 0) return 1.0;
    f64 r = 1.0;
    for (u64 i = 0; i < kk; ++i) {
        r = r * as<f64>(n - i) / as<f64>(i + 1);
        if (is_inf(r)) return Limits<f64>::infinity();
    }
    return keel::round(r);
}

Result<usize> nchoosek_row_count(usize n, usize k) noexcept {
    if (k > n) return ErrorCode::InvalidArgument;
    const usize kk = (k > n - k) ? (n - k) : k;
    if (kk == 0) return usize{1};
    usize r = 1;
    for (usize i = 0; i < kk; ++i) {
        const usize num = n - i;
        usize den = i + 1;
        const usize g = keel::gcd(r, den);
        r /= g;
        den /= g;
        const usize num_div = num / den;
        if (r > Limits<usize>::kMax / num_div) {
            return ErrorCode::Overflow;
        }
        r *= num_div;
    }
    return r;
}

Error nchoosek_table(ArrayRef<f64> v, usize k, MutMatRef<f64> out, Allocator* scratch_alloc) {
    const usize n = v.size();
    if (k > n) return ErrorCode::InvalidArgument;
    if (k == 0) {
        return (out.cols() == 0) ? Error::ok() : ErrorCode::InvalidArgument;
    }

    const Result<usize> rows_res = nchoosek_row_count(n, k);
    if (rows_res.is_err()) return rows_res.error();
    const usize rows = *rows_res;
    if (out.rows() != rows || out.cols() != k) return ErrorCode::InvalidArgument;

    ArenaTemp scratch = get_scratch(scratch_alloc);
    Array<usize> idx(k, scratch.allocator());
    for (usize i = 0; i < k; ++i) idx[i] = i;

    usize row = 0;
    while (true) {
        for (usize j = 0; j < k; ++j) {
            out(row, j) = v[idx[j]];
        }
        ++row;
        usize i = k;
        while (i-- > 0) {
            if (idx[i] != n - k + i) {
                ++idx[i];
                for (usize j = i + 1; j < k; ++j) {
                    idx[j] = idx[j - 1] + 1;
                }
                break;
            }
            if (i == 0) {
                row = rows;
            }
        }
        if (row >= rows) break;
    }
    return Error::ok();
}

Error perms_table(ArrayRef<f64> v, MutMatRef<f64> out, Allocator* scratch_alloc) {
    if (v.empty()) {
        return (out.cols() == 0) ? Error::ok() : ErrorCode::InvalidArgument;
    }
    const usize n = v.size();
    if (n > kPermsMaxN) return ErrorCode::InvalidArgument;

    const usize rows = as<usize>(factorial_u64(n));
    if (out.rows() != rows || out.cols() != n) return ErrorCode::InvalidArgument;

    ArenaTemp scratch = get_scratch(scratch_alloc);
    Array<f64> cur(v, scratch.allocator());
    keel::sort(cur.begin(), cur.end(), [](f64 a, f64 b) noexcept { return a > b; });

    usize row = 0;
    do {
        for (usize c = 0; c < n; ++c) {
            out(row, c) = cur[c];
        }
        ++row;
    } while (keel::prev_permutation(cur.begin(), cur.end()));

    return Error::ok();
}

bool is_prime_u64(u64 n) noexcept {
    if (n < 2) return false;
    static constexpr u64 kSmallPrimes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (u64 p : kSmallPrimes) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    if (n < 41ULL * 41ULL) return true;

    // Deterministic 7-base Sinclair Miller-Rabin witnesses (proven exact for all u64 < 2^64).
    u64 d = n - 1;
    u32 s = 0;
    while ((d & 1ULL) == 0ULL) {
        d >>= 1;
        ++s;
    }
    static constexpr u64 kWitnesses[] = {2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL};
    for (u64 a : kWitnesses) {
        if (a % n == 0) continue;
        u64 x = pow_mod_u64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (u32 r = 1; r < s; ++r) {
            x = mul_mod_u64(x, x, n);
            if (x == n - 1) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

void is_prime_f64_batch(ArrayRef<f64> in, MutArrayRef<u8> out) noexcept {
    const usize n = keel::min(in.size(), out.size());
    const f64 max_u64_f64 = as<f64>(Limits<u64>::kMax);
    for (usize i = 0; i < n; ++i) {
        const f64 v = in[i];
        out[i] = (is_finite(v) && v >= 0.0 && v == keel::floor(v) && v < max_u64_f64 &&
                  is_prime_u64(as<u64>(v)))
                     ? u8{1}
                     : u8{0};
    }
}

Array<u64> primes_up_to(u64 n, Allocator* alloc) {
    Array<u64> out(alloc);
    if (n < 2) return out;
    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> composite(as<usize>(n + 1), u8{0}, scratch.allocator());
    for (u64 i = 2; i <= n / i; ++i) {
        if (!composite[as<usize>(i)]) {
            for (u64 j = i * i; j <= n; j += i) {
                composite[as<usize>(j)] = 1;
            }
        }
    }
    const usize est = as<usize>(as<f64>(n) / keel::log(as<f64>(n) + 1.0)) + 2;
    out.reserve(est);
    for (u64 i = 2; i <= n; ++i) {
        if (!composite[as<usize>(i)]) out.push_back(i);
    }
    return out;
}

Result<Array<u64>> factor_u64(u64 n, Allocator* alloc) {
    if (n == 0) {
        return ErrorCode::InvalidArgument;
    }
    Array<u64> out(alloc);
    if (n == 1) {
        return out;
    }
    u64 m = n;
    while ((m & 1ULL) == 0) {
        out.push_back(2);
        m >>= 1;
    }
    for (u64 p = 3; p <= m / p; p += 2) {
        while (m % p == 0) {
            out.push_back(p);
            m /= p;
        }
    }
    if (m > 1) out.push_back(m);
    return out;
}

Error colperm_order(MatRef<f64> a, MutArrayRef<usize> order_out, Allocator* scratch_alloc) {
    return colperm_order_impl(a, order_out, scratch_alloc,
                              [](f64 v) noexcept { return v != 0.0; });
}

Error colperm_order(MatRef<c64> a, MutArrayRef<usize> order_out, Allocator* scratch_alloc) {
    return colperm_order_impl(a, order_out, scratch_alloc, [](c64 v) noexcept {
        return v.real() != 0.0 || v.imag() != 0.0;
    });
}

} // namespace stem::specfun
