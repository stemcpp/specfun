#include "stem/specfun.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/bits.h"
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

template <typename ElemT, typename IsNonZero>
Error symrcm_order_impl(MatRef<ElemT> a, MutArrayRef<usize> order_out, Allocator* scratch_alloc,
                        IsNonZero is_nz) {
    const usize n = a.rows();
    if (a.cols() != n || order_out.size() < n) return ErrorCode::InvalidArgument;
    if (n == 0) return Error::ok();

    ArenaTemp scratch = get_scratch(scratch_alloc);
    Allocator* sa = scratch.allocator();

    Array<Array<usize>> adj(sa);
    adj.reserve(n);
    for (usize i = 0; i < n; ++i) {
        adj.push_back(Array<usize>(sa));
    }

    for (usize i = 0; i < n; ++i) {
        for (usize j = 0; j < n; ++j) {
            if (i == j) continue;
            if (is_nz(a(i, j)) || is_nz(a(j, i))) {
                adj[i].push_back(j);
            }
        }
    }

    for (usize i = 0; i < n; ++i) {
        keel::sort(adj[i].begin(), adj[i].end(), [&](usize u, usize v) noexcept {
            if (adj[u].size() != adj[v].size()) {
                return adj[u].size() < adj[v].size();
            }
            return u < v;
        });
    }

    Array<u8> visited(n, u8{0}, sa);
    Array<usize> comp(sa);
    Array<usize> queue(sa);
    usize out_pos = 0;

    for (usize start_cand = 0; start_cand < n; ++start_cand) {
        if (visited[start_cand] != 0u) continue;

        usize start = start_cand;
        for (usize i = start_cand + 1u; i < n; ++i) {
            if (visited[i] == 0u && adj[i].size() < adj[start].size()) {
                start = i;
            }
        }

        comp.clear();
        queue.clear();
        usize head = 0;

        visited[start] = 1u;
        queue.push_back(start);
        comp.push_back(start);

        while (head < queue.size()) {
            const usize u = queue[head++];
            for (usize v : adj[u]) {
                if (visited[v] == 0u) {
                    visited[v] = 1u;
                    queue.push_back(v);
                    comp.push_back(v);
                }
            }
        }

        keel::reverse(comp.begin(), comp.end());
        for (usize node : comp) {
            order_out[out_pos++] = node;
        }
    }

    return Error::ok();
}

template <typename T>
inline u64 abs_to_u64(T x) noexcept {
    if constexpr (keel::IsUnsigned<T>) {
        return as<u64>(x);
    } else {
        const i64 v = as<i64>(x);
        return (v < 0) ? (0ULL - as<u64>(v)) : as<u64>(v);
    }
}

inline bool try_f64_to_i64(f64 v, i64& out) noexcept {
    constexpr f64 kMaxExactI64F64 = 9223372036854774784.0;
    if (!is_finite(v) || v != keel::floor(v)) return false;
    if (v < -9223372036854775808.0 || v > kMaxExactI64F64) return false;
    out = as<i64>(keel::trunc(v));
    return true;
}

template <typename T>
inline T clamp_signed(i64 v) noexcept {
    if constexpr (keel::IsSame<T, f64>) {
        return as<f64>(v);
    } else {
        if (v > Limits<T>::kMax) return Limits<T>::kMax;
        if (v < Limits<T>::kMin) return Limits<T>::kMin;
        return as<T>(v);
    }
}

constexpr usize kMaxNdBroadcast = 32;

inline bool build_broadcast_strides(ArrayRef<usize> dims_a,
                                    ArrayRef<usize> dims_b,
                                    ArrayRef<usize> dims_out,
                                    usize& ndim_out,
                                    usize& total_out,
                                    usize (&stride_a)[kMaxNdBroadcast],
                                    usize (&stride_b)[kMaxNdBroadcast]) noexcept {
    ndim_out = dims_out.size();
    if (ndim_out == 0 || ndim_out > kMaxNdBroadcast) return false;
    usize total = 1;
    usize raw_sa = 1;
    usize raw_sb = 1;
    for (usize d = 0; d < ndim_out; ++d) {
        const usize do_ = dims_out[d];
        const usize da = (d < dims_a.size()) ? dims_a[d] : 1u;
        const usize db = (d < dims_b.size()) ? dims_b[d] : 1u;
        if ((da != do_ && da != 1u) || (db != do_ && db != 1u)) return false;
        stride_a[d] = (da == 1u) ? 0u : raw_sa;
        stride_b[d] = (db == 1u) ? 0u : raw_sb;
        raw_sa *= da;
        raw_sb *= db;
        total *= do_;
    }
    for (usize d = ndim_out; d < dims_a.size(); ++d) {
        if (dims_a[d] != 1u) return false;
    }
    for (usize d = ndim_out; d < dims_b.size(); ++d) {
        if (dims_b[d] != 1u) return false;
    }
    total_out = total;
    return true;
}

template <typename Fn>
Error run_broadcast_nd(ArrayRef<usize> dims_a,
                       ArrayRef<usize> dims_b,
                       ArrayRef<usize> dims_out,
                       Fn&& fn) noexcept {
    usize ndim = 0;
    usize total = 0;
    usize sa[kMaxNdBroadcast]{};
    usize sb[kMaxNdBroadcast]{};
    if (!build_broadcast_strides(dims_a, dims_b, dims_out, ndim, total, sa, sb)) {
        return ErrorCode::InvalidArgument;
    }
    if (total == 0) return Error::ok();

    if (ndim == 1 || (sa[0] == 1u && sb[0] == 1u && total == dims_out[0])) {
        for (usize i = 0; i < total; ++i) {
            if (!fn(i, i * sa[0], i * sb[0])) return ErrorCode::InvalidArgument;
        }
        return Error::ok();
    }

    usize coords[kMaxNdBroadcast]{};
    usize a_off = 0;
    usize b_off = 0;
    for (usize out_idx = 0; out_idx < total; ++out_idx) {
        if (!fn(out_idx, a_off, b_off)) return ErrorCode::InvalidArgument;
        for (usize d = 0; d < ndim; ++d) {
            ++coords[d];
            a_off += sa[d];
            b_off += sb[d];
            if (coords[d] < dims_out[d]) break;
            a_off -= coords[d] * sa[d];
            b_off -= coords[d] * sb[d];
            coords[d] = 0;
        }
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

Error nchoosek_index_table(usize n, usize k, MutMatRef<usize> out, Allocator* scratch_alloc) {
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
            out(row, j) = idx[j];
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

Error perms_index_table(usize n, MutMatRef<usize> out, Allocator* scratch_alloc) {
    if (n == 0) {
        return (out.cols() == 0) ? Error::ok() : ErrorCode::InvalidArgument;
    }
    if (n > kPermsMaxN) return ErrorCode::InvalidArgument;

    const usize rows = as<usize>(factorial_u64(n));
    if (out.rows() != rows || out.cols() != n) return ErrorCode::InvalidArgument;

    ArenaTemp scratch = get_scratch(scratch_alloc);
    Array<usize> cur(n, scratch.allocator());
    for (usize i = 0; i < n; ++i) cur[i] = n - 1u - i;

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

Error symrcm_order(MatRef<f64> a, MutArrayRef<usize> order_out, Allocator* scratch_alloc) {
    return symrcm_order_impl(a, order_out, scratch_alloc,
                             [](f64 v) noexcept { return v != 0.0; });
}

Error symrcm_order(MatRef<c64> a, MutArrayRef<usize> order_out, Allocator* scratch_alloc) {
    return symrcm_order_impl(a, order_out, scratch_alloc, [](c64 v) noexcept {
        return v.real() != 0.0 || v.imag() != 0.0;
    });
}

template <typename T>
Error gcd_broadcast(const T* a, ArrayRef<usize> dims_a,
                    const T* b, ArrayRef<usize> dims_b,
                    T* g_out, ArrayRef<usize> dims_out) noexcept {
    if (!a || !b || !g_out) return ErrorCode::InvalidArgument;
    return run_broadcast_nd(dims_a, dims_b, dims_out, [&](usize out_i, usize a_i, usize b_i) noexcept -> bool {
        if constexpr (keel::IsSame<T, f64>) {
            i64 ia = 0;
            i64 ib = 0;
            if (!try_f64_to_i64(a[a_i], ia) || !try_f64_to_i64(b[b_i], ib)) return false;
            g_out[out_i] = as<f64>(keel::gcd(abs_to_u64(ia), abs_to_u64(ib)));
        } else {
            const u64 g = keel::gcd(abs_to_u64(a[a_i]), abs_to_u64(b[b_i]));
            const u64 cap = as<u64>(Limits<T>::kMax);
            g_out[out_i] = as<T>(g > cap ? cap : g);
        }
        return true;
    });
}

template <typename T>
Error ext_gcd_broadcast(const T* a, ArrayRef<usize> dims_a,
                        const T* b, ArrayRef<usize> dims_b,
                        T* g_out, T* u_out, T* v_out,
                        ArrayRef<usize> dims_out) noexcept {
    if (!a || !b || !g_out || !u_out) return ErrorCode::InvalidArgument;
    return run_broadcast_nd(dims_a, dims_b, dims_out, [&](usize out_i, usize a_i, usize b_i) noexcept -> bool {
        i64 ia = 0;
        i64 ib = 0;
        if constexpr (keel::IsSame<T, f64>) {
            if (!try_f64_to_i64(a[a_i], ia) || !try_f64_to_i64(b[b_i], ib)) return false;
        } else {
            ia = as<i64>(a[a_i]);
            ib = as<i64>(b[b_i]);
        }
        const keel::ExtGcd r = keel::ext_gcd(ia, ib);
        g_out[out_i] = clamp_signed<T>(r.g);
        u_out[out_i] = clamp_signed<T>(r.u);
        if (v_out) v_out[out_i] = clamp_signed<T>(r.v);
        return true;
    });
}

template <typename T>
Error lcm_broadcast(const T* a, ArrayRef<usize> dims_a,
                    const T* b, ArrayRef<usize> dims_b,
                    T* l_out, ArrayRef<usize> dims_out) noexcept {
    if (!a || !b || !l_out) return ErrorCode::InvalidArgument;
    return run_broadcast_nd(dims_a, dims_b, dims_out, [&](usize out_i, usize a_i, usize b_i) noexcept -> bool {
        if constexpr (keel::IsSame<T, f64>) {
            i64 ia = 0;
            i64 ib = 0;
            if (!try_f64_to_i64(a[a_i], ia) || !try_f64_to_i64(b[b_i], ib)) return false;
            const u64 ax = abs_to_u64(ia);
            const u64 ay = abs_to_u64(ib);
            const auto opt = keel::checked_lcm(ax, ay);
            if (opt.has_value()) {
                l_out[out_i] = as<f64>(*opt);
            } else {
                const u64 g = keel::gcd(ax, ay);
                l_out[out_i] = as<f64>(ax / g) * as<f64>(ay);
            }
        } else {
            const auto opt = keel::checked_lcm(abs_to_u64(a[a_i]), abs_to_u64(b[b_i]));
            const u64 cap = as<u64>(Limits<T>::kMax);
            l_out[out_i] = (!opt.has_value() || *opt > cap) ? Limits<T>::kMax : as<T>(*opt);
        }
        return true;
    });
}

template Error gcd_broadcast<keel::i8>(const keel::i8*, ArrayRef<usize>, const keel::i8*, ArrayRef<usize>, keel::i8*, ArrayRef<usize>) noexcept;
template Error gcd_broadcast<keel::i16>(const keel::i16*, ArrayRef<usize>, const keel::i16*, ArrayRef<usize>, keel::i16*, ArrayRef<usize>) noexcept;
template Error gcd_broadcast<i32>(const i32*, ArrayRef<usize>, const i32*, ArrayRef<usize>, i32*, ArrayRef<usize>) noexcept;
template Error gcd_broadcast<keel::i64>(const keel::i64*, ArrayRef<usize>, const keel::i64*, ArrayRef<usize>, keel::i64*, ArrayRef<usize>) noexcept;
template Error gcd_broadcast<u8>(const u8*, ArrayRef<usize>, const u8*, ArrayRef<usize>, u8*, ArrayRef<usize>) noexcept;
template Error gcd_broadcast<keel::u16>(const keel::u16*, ArrayRef<usize>, const keel::u16*, ArrayRef<usize>, keel::u16*, ArrayRef<usize>) noexcept;
template Error gcd_broadcast<keel::u32>(const keel::u32*, ArrayRef<usize>, const keel::u32*, ArrayRef<usize>, keel::u32*, ArrayRef<usize>) noexcept;
template Error gcd_broadcast<u64>(const u64*, ArrayRef<usize>, const u64*, ArrayRef<usize>, u64*, ArrayRef<usize>) noexcept;
template Error gcd_broadcast<f64>(const f64*, ArrayRef<usize>, const f64*, ArrayRef<usize>, f64*, ArrayRef<usize>) noexcept;

template Error ext_gcd_broadcast<keel::i8>(const keel::i8*, ArrayRef<usize>, const keel::i8*, ArrayRef<usize>, keel::i8*, keel::i8*, keel::i8*, ArrayRef<usize>) noexcept;
template Error ext_gcd_broadcast<keel::i16>(const keel::i16*, ArrayRef<usize>, const keel::i16*, ArrayRef<usize>, keel::i16*, keel::i16*, keel::i16*, ArrayRef<usize>) noexcept;
template Error ext_gcd_broadcast<i32>(const i32*, ArrayRef<usize>, const i32*, ArrayRef<usize>, i32*, i32*, i32*, ArrayRef<usize>) noexcept;
template Error ext_gcd_broadcast<keel::i64>(const keel::i64*, ArrayRef<usize>, const keel::i64*, ArrayRef<usize>, keel::i64*, keel::i64*, keel::i64*, ArrayRef<usize>) noexcept;
template Error ext_gcd_broadcast<f64>(const f64*, ArrayRef<usize>, const f64*, ArrayRef<usize>, f64*, f64*, f64*, ArrayRef<usize>) noexcept;

template Error lcm_broadcast<keel::i8>(const keel::i8*, ArrayRef<usize>, const keel::i8*, ArrayRef<usize>, keel::i8*, ArrayRef<usize>) noexcept;
template Error lcm_broadcast<keel::i16>(const keel::i16*, ArrayRef<usize>, const keel::i16*, ArrayRef<usize>, keel::i16*, ArrayRef<usize>) noexcept;
template Error lcm_broadcast<i32>(const i32*, ArrayRef<usize>, const i32*, ArrayRef<usize>, i32*, ArrayRef<usize>) noexcept;
template Error lcm_broadcast<keel::i64>(const keel::i64*, ArrayRef<usize>, const keel::i64*, ArrayRef<usize>, keel::i64*, ArrayRef<usize>) noexcept;
template Error lcm_broadcast<u8>(const u8*, ArrayRef<usize>, const u8*, ArrayRef<usize>, u8*, ArrayRef<usize>) noexcept;
template Error lcm_broadcast<keel::u16>(const keel::u16*, ArrayRef<usize>, const keel::u16*, ArrayRef<usize>, keel::u16*, ArrayRef<usize>) noexcept;
template Error lcm_broadcast<keel::u32>(const keel::u32*, ArrayRef<usize>, const keel::u32*, ArrayRef<usize>, keel::u32*, ArrayRef<usize>) noexcept;
template Error lcm_broadcast<u64>(const u64*, ArrayRef<usize>, const u64*, ArrayRef<usize>, u64*, ArrayRef<usize>) noexcept;
template Error lcm_broadcast<f64>(const f64*, ArrayRef<usize>, const f64*, ArrayRef<usize>, f64*, ArrayRef<usize>) noexcept;

} // namespace stem::specfun
