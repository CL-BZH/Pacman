// numpy's legacy random generator (np.random.seed, np.random.random, randint, binomial,
// multinomial), reproduced bit for bit: the same Mersenne Twister (MT19937) and the same
// algorithms as numpy's RandomState, so that a game played in C++ draws exactly the numbers it
// draws in Python. The state can be copied from and to numpy (np.random.get_state()).
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace pacman {

class Random {
public:
    static constexpr int kN = 624;

    explicit Random(std::uint32_t seed = 5489u) { seed_with(seed); }

    // np.random.seed(seed) with an integer seed (numpy: mt19937_seed, Matsumoto and Nishimura's
    // init_genrand).
    void seed_with(std::uint32_t seed) {
        mt_[0] = seed;
        for (int i = 1; i < kN; ++i)
            mt_[i] = 1812433253u * (mt_[i - 1] ^ (mt_[i - 1] >> 30)) + static_cast<std::uint32_t>(i);
        pos_ = kN;
    }

    // The state as numpy gives it: the 624 words and the position (np.random.get_state()[1:3]).
    std::vector<std::uint32_t> key() const { return {mt_.begin(), mt_.end()}; }
    int pos() const { return pos_; }
    void set_state(const std::vector<std::uint32_t>& key, int pos) {
        if (key.size() != kN) throw std::invalid_argument("Random: the key must have 624 words");
        for (int i = 0; i < kN; ++i) mt_[i] = key[i];
        pos_ = pos;
    }

    // One 32-bit output of the Mersenne Twister (numpy: mt19937_next32).
    std::uint32_t next_uint32() {
        if (pos_ == kN) generate();
        std::uint32_t y = mt_[pos_++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= (y >> 18);
        return y;
    }

    // np.random.random(): a double in [0, 1) with 53 random bits, from two outputs.
    double next_double() {
        const std::int32_t a = static_cast<std::int32_t>(next_uint32() >> 5);
        const std::int32_t b = static_cast<std::int32_t>(next_uint32() >> 6);
        return (a * 67108864.0 + b) / 9007199254740992.0;
    }

    // np.random.randint(low, high): numpy's legacy bounded integers (a mask and rejection).
    std::int64_t randint(std::int64_t low, std::int64_t high) {
        const std::uint64_t rng = static_cast<std::uint64_t>(high - 1 - low);
        if (rng == 0) return low;
        if (rng > 0xFFFFFFFFull) throw std::invalid_argument("Random::randint: range too large");
        if (rng == 0xFFFFFFFFull) return low + next_uint32();
        std::uint32_t mask = static_cast<std::uint32_t>(rng);
        mask |= mask >> 1; mask |= mask >> 2; mask |= mask >> 4; mask |= mask >> 8; mask |= mask >> 16;
        std::uint32_t v;
        while ((v = (next_uint32() & mask)) > rng) {}
        return low + v;
    }

    // np.random.binomial(n, p), for n * min(p, 1 - p) <= 30 (numpy's inversion algorithm; the
    // games use n = 1). As numpy's legacy generator, it draws even when p is 0 or 1.
    std::int64_t binomial(std::int64_t n, double p) {
        if (p <= 0.5) {
            if (p * n > 30.0) throw std::invalid_argument("Random::binomial: n p > 30 not ported");
            return binomial_inversion(n, p);
        }
        const double q = 1.0 - p;
        if (q * n > 30.0) throw std::invalid_argument("Random::binomial: n q > 30 not ported");
        return n - binomial_inversion(n, q);
    }

    // How np.random.multinomial treats a category of probability 0: numpy up to 2.4 returns 0
    // without a draw (random_binomial's shortcut); numpy 2.5 draws, as binomial(n, 0) does. Set
    // from the installed numpy when the module is loaded (cpp/build.py).
    static inline bool multinomial_skips_zero = false;

    // np.random.multinomial(n, p) (a binomial for each category but the last); returns the counts.
    std::vector<std::int64_t> multinomial(std::int64_t n, const std::vector<double>& p) {
        const std::size_t d = p.size();
        std::vector<std::int64_t> out(d, 0);
        double remaining_p = 1.0;
        std::int64_t dn = n;
        for (std::size_t j = 0; j + 1 < d; ++j) {
            const double pj = p[j] / remaining_p;
            out[j] = (multinomial_skips_zero && pj == 0.0) ? 0 : binomial(dn, pj);
            dn -= out[j];
            if (dn <= 0) break;
            remaining_p -= p[j];
        }
        if (dn > 0) out[d - 1] = dn;
        return out;
    }

private:
    void generate() {
        constexpr std::uint32_t kUpper = 0x80000000u, kLower = 0x7fffffffu, kMatrixA = 0x9908b0dfu;
        int i = 0;
        for (; i < kN - 397; ++i) {
            const std::uint32_t y = (mt_[i] & kUpper) | (mt_[i + 1] & kLower);
            mt_[i] = mt_[i + 397] ^ (y >> 1) ^ ((y & 1u) ? kMatrixA : 0u);
        }
        for (; i < kN - 1; ++i) {
            const std::uint32_t y = (mt_[i] & kUpper) | (mt_[i + 1] & kLower);
            mt_[i] = mt_[i + (397 - kN)] ^ (y >> 1) ^ ((y & 1u) ? kMatrixA : 0u);
        }
        const std::uint32_t y = (mt_[kN - 1] & kUpper) | (mt_[0] & kLower);
        mt_[kN - 1] = mt_[396] ^ (y >> 1) ^ ((y & 1u) ? kMatrixA : 0u);
        pos_ = 0;
    }

    // numpy's random_binomial_inversion.
    std::int64_t binomial_inversion(std::int64_t n, double p) {
        const double q = 1.0 - p;
        const double qn = std::exp(n * std::log(q));
        const double np = n * p;
        const std::int64_t bound = static_cast<std::int64_t>(
            std::min(static_cast<double>(n), np + 10.0 * std::sqrt(np * q + 1)));
        std::int64_t x = 0;
        double px = qn;
        double u = next_double();
        while (u > px) {
            ++x;
            if (x > bound) {
                x = 0;
                px = qn;
                u = next_double();
            } else {
                u -= px;
                px = ((n - x + 1) * p * px) / (x * q);
            }
        }
        return x;
    }

    std::array<std::uint32_t, kN> mt_{};
    int pos_ = kN;
};

}  // namespace pacman
