#include <random>
#if defined(ARDUINO) && !defined(NISPS_HOST_BUILD)
#include <Arduino.h>
#endif

static inline uint32_t ou_noise_seed_source() noexcept {
#if defined(ARDUINO) && !defined(NISPS_HOST_BUILD)
    // On RP2350/newlib std::random_device depends on _getentropy which isn't
    // implemented. Use a cheap, decent-enough seed from runtime timing +
    // analog noise.
    uint32_t s = (uint32_t)micros();
    s ^= (uint32_t)analogRead(A0) << 16;
    s ^= (uint32_t)analogRead(A1);
    return s;
#else
    return std::random_device{}();
#endif
}

class OrnsteinUhlenbeckNoise {
public:
    OrnsteinUhlenbeckNoise(float theta, float mu, float sigma, float dt, float initial = 0.0)
        : theta(theta), mu(mu), sigma(sigma), dt(dt), x(initial),
          generator(ou_noise_seed_source()), distribution(0.0, 1.0) {}

    float sample() {
        float dW = distribution(generator) * std::sqrt(dt); // Wiener process increment
        x += theta * (mu - x) * dt + sigma * dW;
        return x;
    }

    void setSigma(float new_sigma) {
        sigma = new_sigma;
        if (sigma == 0.0f) {
            reset();
        }        
    }

    void reset() {
        x = 0.f;
    }

private:
    float theta;   // Mean reversion speed
    float mu;      // Long-term mean
    float sigma;   // Volatility (noise intensity)
    float dt;      // Time step
    float x;       // Current state

    std::mt19937 generator;
    std::normal_distribution<float> distribution;
};