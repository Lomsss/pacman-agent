// Small policy net: logit(a) = w3.relu(W2.relu(Wg g + Wa a + b1) + b2) + beta * engine flag
#pragma once
#include "feat.h"
constexpr int H1 = 320, H2 = 128;
constexpr int NPARAM = NG * H1 + NA * H1 + H1 + H1 * H2 + H2 + H2 + 1;
struct Net {
    std::vector<float> Wg, Wa, b1, W2, b2, w3; float beta = 0; bool ready = false;  // Wg: [NG][H1], W2: [H1][H2]
    void load(const float* p) {
        auto take = [&](std::vector<float>& v, int n) { v.assign(p, p + n); p += n; };
        take(Wg, NG * H1); take(Wa, NA * H1); take(b1, H1); take(W2, H1 * H2); take(b2, H2); take(w3, H2); beta = *p; ready = true;
    }
    static void axpy(float* __restrict y, const float* __restrict x, float a, int n) { for (int i = 0; i < n; i++) y[i] += a * x[i]; }
    void logits(const float* g, const float (*a)[NA], const bool* legal, float* out) const {
        float base[H1]; memcpy(base, b1.data(), sizeof base);
        for (int i = 0; i < NG; i++) if (g[i] != 0) axpy(base, &Wg[i * H1], g[i], H1);
        for (int k = 0; k < 5; k++) {
            if (!legal[k]) { out[k] = -1e9f; continue; }
            float h[H1], h2[H2]; memcpy(h, base, sizeof h);
            for (int i = 0; i < NA; i++) if (a[k][i] != 0) axpy(h, &Wa[i * H1], a[k][i], H1);
            memcpy(h2, b2.data(), sizeof h2);
            for (int i = 0; i < H1; i++) if (h[i] > 0) axpy(h2, &W2[i * H2], h[i], H2);
            float s = 0; for (int i = 0; i < H2; i++) if (h2[i] > 0) s += w3[i] * h2[i];
            out[k] = s + beta * a[k][2];
        }
    }
};
