#include "stem/specfun.h"

#if defined(STEM_SPECFUN_WITH_THREADS)
#include "keel/thread_pool.h"
#endif

namespace stem::specfun {

using keel::as;

namespace {

#if defined(STEM_SPECFUN_WITH_THREADS)
inline constexpr usize kSpecfunThreshold = 2048;
#endif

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

template <RealScalar T>
void erf(const T* in, T* out, usize n) noexcept {
    specfun_parallel(n, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = as<T>(stem::specfun::erf(as<f64>(in[i])));
    });
}

template <RealScalar T>
void erfc(const T* in, T* out, usize n) noexcept {
    specfun_parallel(n, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = as<T>(stem::specfun::erfc(as<f64>(in[i])));
    });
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
