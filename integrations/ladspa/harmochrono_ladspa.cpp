// LADSPA port of the HarmoChrono 48 kHz causal streaming voice isolator.
//
// Mirrors harmochrono/runtime.py VoiceIsolator.step_10ms() (CPU path): causal STFT
// (N_FFT=2048, HOP=480, periodic Hann) -> 10 ms ONNX graph through ONNX Runtime ->
// exact-OLA iSTFT of the predicted delta, added to the delay-aligned dry signal.
// Mono in / mono out plus a few controls, so it drops into a PipeWire filter-chain
// `type = ladspa` node the same way the DeepFilterNet plugin does.
//
// Inference runs on a worker thread, never in the host's audio callback: one
// 10 ms step costs ~9 ms on a laptop CPU, so a few of them inside one PipeWire
// cycle would stall the whole graph. run() only moves samples through lock-free
// rings. A frame whose result is not ready when it is due plays dry for that
// frame (latency stays constant, the graph never waits); a worker that falls
// hopelessly behind resets the model and restarts from the newest frame.
//
// Environment (read once per instance):
//   HARMOCHRONO_MODEL    .onnx path (default: HC_DEFAULT_MODEL, baked in by the build)
//   HARMOCHRONO_THREADS  ONNX Runtime intra-op threads (default 2)
//   HARMOCHRONO_STATS=1  print inference timing and late-frame counts on unload
//   HARMOCHRONO_RT       SCHED_FIFO priority for the worker and the ONNX pool
//                        (default 10, below PipeWire's 88 data-loop; 0 = SCHED_OTHER)
//   HARMOCHRONO_CPUS     CPU list to pin to ("0-7"), or "any" (default: the P-cores
//                        from /sys/devices/cpu_core/cpus, empty on a non-hybrid CPU)
//   HARMOCHRONO_GATE            0 disables the silence gate below (default on)
//   HARMOCHRONO_GATE_DBFS       dBFS floor below which the model's delta is
//                               faded to 0 (default -38)
//   HARMOCHRONO_GATE_RANGE      dB above the floor where the gate is fully
//                               open (default 8)
//   HARMOCHRONO_GATE_ATTACK_MS  gate open time constant (default 20)
//   HARMOCHRONO_GATE_RELEASE_MS gate close time constant (default 150)
//
// Measured on a real mic: fed room-noise-floor input (well below any speech),
// the model does not output near-silence but a near-constant ~108 Hz tone 22 dB
// louder than the true floor, while genuinely suppressing the floor itself - a
// hallucination, not a leftover. The model still runs every frame so its
// attention/SSM state tracks the stream with no cold start when speech
// resumes; only its delta's contribution to the output is faded by the input
// frame's own energy, so near-silence plays the dry floor instead of the tone.
//
// Controls:
//   Suppression Level  0..100 % wet mix of the denoising delta (default 100)
//   Buffer Frames      10 ms frames of jitter buffer, 1..48, read when processing
//                      starts; 0 = auto: one host block rounded up to frames
//                      plus two frames of jitter margin, growing (once per
//                      larger block size, a short repeat of audio) if the host
//                      later sends bigger blocks
//   latency (output)   total delay in samples, 0 in pass-through
//
// Anything wrong (model missing, block-mode graph, rate != 48 kHz) turns the
// instance into a plain pass-through, and a failed Run into delayed dry audio:
// a broken denoiser must never mute the microphone.
//
// Latency: 2528 samples algorithmic (32.67 ms causal pad + 2 lookahead frames)
// plus 480 * (1 + buffer frames) of framing and jitter buffer; reported on the
// "latency" output port. With 1024-sample blocks and auto buffer: 5408 (112.7 ms);
// with the 8192-sample blocks of a high-stability profile: 12608 (262.7 ms).
//
// SPDX-License-Identifier: Apache-2.0

#include <ladspa.h>
#include <onnxruntime_cxx_api.h>

#include <pthread.h>
#include <semaphore.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#ifndef HC_DEFAULT_MODEL
#define HC_DEFAULT_MODEL ""
#endif

// One 10 ms step needs ~18 ms of core time on two threads, so on a loaded
// machine the denoiser must not share a core the way ordinary work does. The
// audio host already grants those privileges (PipeWire's PAM limits: rtprio 95,
// nice -11), so the worker and the ONNX Runtime pool run SCHED_FIFO just below
// the audio data-loop (priority 88) and stay on the fast cores of a hybrid CPU.
// ONNX Runtime creates its pool inside load(), from a thread carrying this
// placement, because new threads inherit policy and affinity.

namespace {

cpu_set_t p_cores() {
    cpu_set_t set;
    CPU_ZERO(&set);
    const char* env = std::getenv("HARMOCHRONO_CPUS");
    std::string buf;
    if (!env || !*env) {
        if (FILE* f = std::fopen("/sys/devices/cpu_core/cpus", "r")) {
            char tmp[128] = {};
            if (std::fgets(tmp, sizeof tmp, f)) buf = tmp;
            std::fclose(f);
        }
        env = buf.c_str();
    }
    if (std::strcmp(env, "any") == 0) return set;
    for (const char* p = env; *p;) {  // "0-7" or "0-3,8"
        char* end = nullptr;
        const long lo = std::strtol(p, &end, 10);
        long hi = lo;
        if (*end == '-') hi = std::strtol(end + 1, &end, 10);
        for (long c = lo; c <= hi && c < CPU_SETSIZE; ++c) CPU_SET(c, &set);
        if (*end != ',') break;
        p = end + 1;
    }
    return set;
}

// Placement for a thread that runs model work: P-cores, then SCHED_FIFO below
// the audio loop. Falls back to the inherited (PipeWire: nice -11) class when
// the process has no RT budget, e.g. outside an @audio session.
void apply_sched() {
    static const cpu_set_t set = p_cores();
    if (CPU_COUNT(&set) > 0) pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    int prio = 10;
    if (const char* r = std::getenv("HARMOCHRONO_RT")) prio = std::atoi(r);
    sched_param sp{};
    sp.sched_priority = prio;
    if (prio > 0 && pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) == 0) return;
    sp.sched_priority = 0;
    pthread_setschedparam(pthread_self(), SCHED_OTHER, &sp);
}

constexpr int kNfft = 2048;
constexpr int kHop = 480;
constexpr int kBins = kNfft / 2 + 1;               // 1025
constexpr int kPadLeft = kNfft - kHop;             // 1568
constexpr int kLookahead = 2;                      // config.json, base and pro
constexpr int kAlgo = kPadLeft + kLookahead * kHop;  // 2528: model output alignment
constexpr int kSpec = kBins * 2;                   // one (re, im) frame
constexpr unsigned long kRate = 48000;
constexpr int kMaxBuffer = 48;                     // two 8192-sample blocks of frames fit
constexpr int kRing = 64;                          // frames in flight between threads
constexpr int kDryRing = 32768;                    // dry delay line, a power of two
static_assert(kMaxBuffer < kRing - 3, "an output slot must not be reused while it is read");
static_assert(kAlgo + kHop * (1 + kMaxBuffer) < kDryRing, "the dry delay must fit the ring");
static_assert((kDryRing & (kDryRing - 1)) == 0, "the dry ring is indexed by masking");
constexpr float kRamp = 1.f / 96;                  // 2 ms fade-in when denoising (re)starts

enum { PORT_IN, PORT_OUT, PORT_LEVEL, PORT_LATENCY, PORT_BUFFER, NUM_PORTS };

// In-place iterative radix-2 complex FFT on doubles, twiddles precomputed.
class Fft {
  public:
    Fft() : re_(kNfft), im_(kNfft), wr_(kNfft / 2), wi_(kNfft / 2), rev_(kNfft) {
        for (int k = 0; k < kNfft / 2; ++k) {
            wr_[k] = std::cos(2.0 * M_PI * k / kNfft);
            wi_[k] = -std::sin(2.0 * M_PI * k / kNfft);
        }
        for (int i = 0, bits = 11; i < kNfft; ++i) {
            int r = 0;
            for (int b = 0; b < bits; ++b)
                if (i & (1 << b)) r |= 1 << (bits - 1 - b);
            rev_[i] = r;
        }
    }
    double* re() { return re_.data(); }
    double* im() { return im_.data(); }

    // Forward: X[k] = sum x[n] e^{-2 pi i kn/N}. Inverse is unnormalized.
    void run(bool inverse) {
        for (int i = 0; i < kNfft; ++i)
            if (i < rev_[i]) {
                std::swap(re_[i], re_[rev_[i]]);
                std::swap(im_[i], im_[rev_[i]]);
            }
        const double sign = inverse ? -1.0 : 1.0;
        for (int len = 2; len <= kNfft; len <<= 1) {
            const int half = len >> 1, step = kNfft / len;
            for (int i = 0; i < kNfft; i += len)
                for (int j = 0; j < half; ++j) {
                    const double wr = wr_[j * step], wi = sign * wi_[j * step];
                    double& ar = re_[i + j];
                    double& ai = im_[i + j];
                    double& br = re_[i + j + half];
                    double& bi = im_[i + j + half];
                    const double tr = br * wr - bi * wi, ti = br * wi + bi * wr;
                    br = ar - tr;
                    bi = ai - ti;
                    ar += tr;
                    ai += ti;
                }
        }
    }

  private:
    std::vector<double> re_, im_, wr_, wi_;
    std::vector<int> rev_;
};

std::vector<int64_t> concrete(std::vector<int64_t> shape) {
    for (auto& d : shape)
        if (d <= 0) d = 1;
    return shape;
}

size_t numel(const std::vector<int64_t>& shape) {
    size_t n = 1;
    for (auto d : shape) n *= static_cast<size_t>(d);
    return n;
}

bool starts(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }
int suffix(const std::string& s, const char* p) { return std::atoi(s.c_str() + std::strlen(p)); }

// The stateful 10 ms model step (worker thread only).
class Model {
  public:
    Model() : win_(kNfft), inv_env_(kHop) {
        for (int i = 0; i < kNfft; ++i)
            win_[i] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * M_PI * i / kNfft));
        std::vector<double> env(kHop, 0.0);
        for (int s = 0; s < kNfft; s += kHop)
            for (int i = s; i < std::min(kNfft, s + kHop); ++i)
                env[i - s] += static_cast<double>(win_[i]) * win_[i];
        for (int i = 0; i < kHop; ++i)
            inv_env_[i] = static_cast<float>(1.0 / std::max(env[i], 1e-12));
    }

    ~Model() { print_stats(); }

    bool load(const char* path) {
        try {
            Ort::SessionOptions so;
            int threads = 2;
            if (const char* t = std::getenv("HARMOCHRONO_THREADS")) threads = std::max(1, std::atoi(t));
            so.SetIntraOpNumThreads(threads);
            so.SetInterOpNumThreads(1);
            so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            // Always-on mic filter: idle pool threads must sleep, not spin a core
            // each (spinning also measured slower here).
            so.AddConfigEntry("session.intra_op.allow_spinning", "0");
            std::exception_ptr err;
            std::thread([&] {
                try {
                    apply_sched();  // the pool inherits this thread's placement
                    sess_ = std::make_unique<Ort::Session>(env_, path, so);
                } catch (...) {
                    err = std::current_exception();
                }
            }).join();
            if (err) std::rethrow_exception(err);
            if (!bind()) return false;
        } catch (const Ort::Exception& e) {
            std::fprintf(stderr, "harmochrono: cannot load '%s': %s (pass-through)\n", path, e.what());
            return false;
        }
        if (std::getenv("HARMOCHRONO_STATS")) step_ms_.reserve(1u << 20);
        std::fprintf(stderr, "harmochrono: loaded %s (layers=%d attn=%d)\n", path, layers_, attn_);
        return true;
    }

    void reset() {
        std::fill(c_hist_.begin(), c_hist_.end(), 0.f);
        std::fill(ola_.begin(), ola_.end(), 0.f);
        std::fill(x_in_.begin(), x_in_.end(), 0.f);
        std::fill(x_apply_.begin(), x_apply_.end(), 0.f);
        for (auto* group : {&conv_, &ssm_[0], &ssm_[1], &k_, &v_, &valid_})
            for (auto& b : *group) std::fill(b.begin(), b.end(), 0.f);
        std::fill(slot_.begin(), slot_.end(), 0);
        xq_head_ = 0;
        xq_len_ = 0;
        frame_pos_ = 0;
        parity_ = 0;
    }

  private:
    // ---- model binding -------------------------------------------------
    // Every tensor lives in a buffer sized once here; the OrtValues wrapping them
    // are built once per parity (SSM state ping-pongs between two banks so the
    // model's out_ssm_i becomes the next frame's ssm_i without a copy).
    bool bind() {
        Ort::AllocatorWithDefaultOptions alloc;
        const size_t n_in = sess_->GetInputCount(), n_out = sess_->GetOutputCount();
        std::vector<std::string> in_names, out_names;
        std::vector<std::vector<int64_t>> in_shapes, out_shapes;
        for (size_t i = 0; i < n_in; ++i) {
            in_names.emplace_back(sess_->GetInputNameAllocated(i, alloc).get());
            in_shapes.push_back(concrete(sess_->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape()));
        }
        for (size_t i = 0; i < n_out; ++i) {
            out_names.emplace_back(sess_->GetOutputNameAllocated(i, alloc).get());
            out_shapes.push_back(concrete(sess_->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape()));
        }

        for (const auto& n : in_names) {
            if (starts(n, "ssm_")) ++layers_;
            if (starts(n, "k_cache_")) ++attn_;
        }
        for (const auto& n : out_names)
            if (starts(n, "out_conv_") || starts(n, "out_k_cache_")) {
                std::fprintf(stderr, "harmochrono: block-mode graph, need the 10 ms variant (pass-through)\n");
                return false;
            }
        conv_.resize(layers_);
        conv_cols_.resize(layers_);
        ssm_[0].resize(layers_);
        ssm_[1].resize(layers_);
        u_cur_.resize(layers_);
        k_.resize(attn_);
        v_.resize(attn_);
        valid_.resize(attn_);
        k_cur_.resize(attn_);
        v_cur_.resize(attn_);
        w_past_.resize(attn_);
        bh_.resize(attn_);
        head_dim_.resize(attn_);
        slot_.assign(attn_, 0);

        // Pass 1: size every buffer (no pointers taken until all resizes are done).
        for (size_t i = 0; i < n_in; ++i) {
            const auto& n = in_names[i];
            const auto& sh = in_shapes[i];
            const size_t cnt = numel(sh);
            if (n == "x_in_ri" || n == "x_apply_ri") {
                if (cnt != static_cast<size_t>(kSpec)) {
                    std::fprintf(stderr, "harmochrono: %s is not one 10 ms frame (pass-through)\n", n.c_str());
                    return false;
                }
                (n == "x_in_ri" ? x_in_ : x_apply_).assign(cnt, 0.f);
            } else if (n == "rope_cos" || n == "rope_sin") {
                half_hd_ = static_cast<int>(sh.back());
                (n == "rope_cos" ? rope_cos_ : rope_sin_).assign(cnt, 0.f);
            } else if (starts(n, "conv_")) {
                const int l = suffix(n, "conv_");
                conv_.at(l).assign(cnt, 0.f);
                conv_cols_[l] = static_cast<int>(sh.back());
            } else if (starts(n, "ssm_")) {
                const int l = suffix(n, "ssm_");
                ssm_[0].at(l).assign(cnt, 0.f);
                ssm_[1][l].assign(cnt, 0.f);
            } else if (starts(n, "k_cache_")) {
                const int a = suffix(n, "k_cache_");
                k_.at(a).assign(cnt, 0.f);
                bh_[a] = static_cast<int>(sh[0] * sh[1]);
                w_past_[a] = static_cast<int>(sh[2]);
                head_dim_[a] = static_cast<int>(sh[3]);
            } else if (starts(n, "v_cache_")) {
                v_.at(suffix(n, "v_cache_")).assign(cnt, 0.f);
            } else if (starts(n, "kv_valid_")) {
                valid_.at(suffix(n, "kv_valid_")).assign(cnt, 0.f);
            } else {
                std::fprintf(stderr, "harmochrono: unknown input %s (pass-through)\n", n.c_str());
                return false;
            }
        }
        for (size_t i = 0; i < n_out; ++i) {
            const auto& n = out_names[i];
            const size_t cnt = numel(out_shapes[i]);
            if (n == "delta_ri") delta_.assign(cnt, 0.f);
            else if (starts(n, "u_cur_")) u_cur_.at(suffix(n, "u_cur_")).assign(cnt, 0.f);
            else if (starts(n, "k_cur_")) k_cur_.at(suffix(n, "k_cur_")).assign(cnt, 0.f);
            else if (starts(n, "v_cur_")) v_cur_.at(suffix(n, "v_cur_")).assign(cnt, 0.f);
            else if (!starts(n, "out_ssm_")) {
                std::fprintf(stderr, "harmochrono: unknown output %s (pass-through)\n", n.c_str());
                return false;
            }
        }
        if (delta_.size() != static_cast<size_t>(kSpec) || half_hd_ == 0 || layers_ == 0) {
            std::fprintf(stderr, "harmochrono: unexpected graph signature (pass-through)\n");
            return false;
        }

        // Pass 2: wrap buffers.
        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto wrap = [&](std::vector<float>& b, const std::vector<int64_t>& sh) {
            return Ort::Value::CreateTensor<float>(mem, b.data(), b.size(), sh.data(), sh.size());
        };
        for (int p = 0; p < 2; ++p) {
            for (size_t i = 0; i < n_in; ++i) {
                const auto& n = in_names[i];
                const auto& sh = in_shapes[i];
                std::vector<float>* b = nullptr;
                if (n == "x_in_ri") b = &x_in_;
                else if (n == "x_apply_ri") b = &x_apply_;
                else if (n == "rope_cos") b = &rope_cos_;
                else if (n == "rope_sin") b = &rope_sin_;
                else if (starts(n, "conv_")) b = &conv_[suffix(n, "conv_")];
                else if (starts(n, "ssm_")) b = &ssm_[p][suffix(n, "ssm_")];
                else if (starts(n, "k_cache_")) b = &k_[suffix(n, "k_cache_")];
                else if (starts(n, "v_cache_")) b = &v_[suffix(n, "v_cache_")];
                else b = &valid_[suffix(n, "kv_valid_")];
                in_vals_[p].push_back(wrap(*b, sh));
            }
            for (size_t i = 0; i < n_out; ++i) {
                const auto& n = out_names[i];
                std::vector<float>* b = nullptr;
                if (n == "delta_ri") b = &delta_;
                else if (starts(n, "u_cur_")) b = &u_cur_[suffix(n, "u_cur_")];
                else if (starts(n, "out_ssm_")) b = &ssm_[1 - p][suffix(n, "out_ssm_")];
                else if (starts(n, "k_cur_")) b = &k_cur_[suffix(n, "k_cur_")];
                else b = &v_cur_[suffix(n, "v_cur_")];
                out_vals_[p].push_back(wrap(*b, out_shapes[i]));
            }
        }
        in_names_ = std::move(in_names);
        out_names_ = std::move(out_names);
        for (auto& n : in_names_) in_cstr_.push_back(n.c_str());
        for (auto& n : out_names_) out_cstr_.push_back(n.c_str());

        inv_freq_.resize(half_hd_);
        for (int t = 0; t < half_hd_; ++t)
            inv_freq_[t] = std::pow(10000.0, -static_cast<double>(t) / half_hd_);
        return true;
    }

  public:
    // One 10 ms frame (runtime.py step_10ms) -> the frame's denoising delta d,
    // to be added to the input delayed by kAlgo samples. False if Run failed.
    bool step(const float* c, float* d) {
        const auto t0 = std::chrono::steady_clock::now();

        // Causal STFT of [c_hist | c].
        double* re = fft_.re();
        double* im = fft_.im();
        for (int i = 0; i < kPadLeft; ++i) re[i] = static_cast<double>(c_hist_[i]) * win_[i];
        for (int i = 0; i < kHop; ++i) re[kPadLeft + i] = static_cast<double>(c[i]) * win_[kPadLeft + i];
        std::fill(im, im + kNfft, 0.0);
        fft_.run(false);
        std::memmove(c_hist_.data(), c_hist_.data() + kHop, (kPadLeft - kHop) * sizeof(float));
        std::memcpy(c_hist_.data() + kPadLeft - kHop, c, kHop * sizeof(float));

        float* xq_tail = xq_[(xq_head_ + xq_len_) % (kLookahead + 1)];
        for (int k = 0; k < kBins; ++k) {
            x_in_[2 * k] = xq_tail[2 * k] = static_cast<float>(re[k]);
            x_in_[2 * k + 1] = xq_tail[2 * k + 1] = static_cast<float>(im[k]);
        }

        // RoPE angles in float64 so an endless stream never drifts.
        for (int t = 0; t < half_hd_; ++t) {
            const double a = std::fmod(static_cast<double>(frame_pos_) * inv_freq_[t], 2.0 * M_PI);
            rope_cos_[t] = static_cast<float>(std::cos(a));
            rope_sin_[t] = static_cast<float>(std::sin(a));
        }
        ++frame_pos_;

        // Lookahead queue: the model applies its mask to the frame 2 hops back.
        bool emit;
        if (xq_len_ < kLookahead) {
            ++xq_len_;
            std::fill(x_apply_.begin(), x_apply_.end(), 0.f);
            emit = false;
        } else {
            std::memcpy(x_apply_.data(), xq_[xq_head_], kSpec * sizeof(float));
            xq_head_ = (xq_head_ + 1) % (kLookahead + 1);
            emit = true;
        }

        try {
            sess_->Run(Ort::RunOptions{nullptr}, in_cstr_.data(), in_vals_[parity_].data(),
                       in_vals_[parity_].size(), out_cstr_.data(), out_vals_[parity_].data(),
                       out_vals_[parity_].size());
        } catch (const Ort::Exception& e) {
            std::fprintf(stderr, "harmochrono: inference failed: %s (dry from now on)\n", e.what());
            return false;
        }
        parity_ ^= 1;  // out_ssm_* now sits in the bank the next frame reads

        for (int l = 0; l < layers_; ++l) {
            const int cols = conv_cols_[l];
            const size_t rows = conv_[l].size() / cols;
            float* cv = conv_[l].data();
            const float* u = u_cur_[l].data();
            for (size_t r = 0; r < rows; ++r, cv += cols) {
                std::memmove(cv, cv + 1, (cols - 1) * sizeof(float));
                cv[cols - 1] = u[r];
            }
        }
        for (int a = 0; a < attn_; ++a) {
            const int w = w_past_[a], d = head_dim_[a], s = slot_[a];
            for (int bh = 0; bh < bh_[a]; ++bh) {
                std::memcpy(&k_[a][(static_cast<size_t>(bh) * w + s) * d], &k_cur_[a][bh * d], d * sizeof(float));
                std::memcpy(&v_[a][(static_cast<size_t>(bh) * w + s) * d], &v_cur_[a][bh * d], d * sizeof(float));
            }
            valid_[a][s] = 1.f;
            slot_[a] = (s + 1) % w;
        }

        if (!emit) {
            std::fill(d, d + kHop, 0.f);
        } else {
            // irfft: Hermitian-extend the 1025 bins; DC/Nyquist imaginary parts are dropped.
            re[0] = delta_[0];
            im[0] = 0.0;
            re[kNfft / 2] = delta_[2 * (kNfft / 2)];
            im[kNfft / 2] = 0.0;
            for (int k = 1; k < kNfft / 2; ++k) {
                re[k] = re[kNfft - k] = delta_[2 * k];
                im[k] = delta_[2 * k + 1];
                im[kNfft - k] = -delta_[2 * k + 1];
            }
            fft_.run(true);
            for (int i = 0; i < kNfft; ++i)
                ola_[i] += static_cast<float>(re[i] / kNfft) * win_[i];
            for (int i = 0; i < kHop; ++i) d[i] = ola_[i] * inv_env_[i];
            std::memmove(ola_.data(), ola_.data() + kHop, (kNfft - kHop) * sizeof(float));
            std::fill(ola_.end() - kHop, ola_.end(), 0.f);
        }

        if (step_ms_.capacity() > step_ms_.size())
            step_ms_.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        return true;
    }

  private:
    void print_stats() {
        if (step_ms_.empty()) return;
        std::sort(step_ms_.begin(), step_ms_.end());
        auto q = [&](double f) { return step_ms_[static_cast<size_t>(f * (step_ms_.size() - 1))]; };
        std::fprintf(stderr, "harmochrono: %zu frames, step p50=%.2f p95=%.2f p99=%.2f max=%.2f ms (budget 10)\n",
                     step_ms_.size(), q(0.5), q(0.95), q(0.99), step_ms_.back());
    }

    Ort::Env env_{ORT_LOGGING_LEVEL_ERROR, "harmochrono"};
    std::unique_ptr<Ort::Session> sess_;
    std::vector<std::string> in_names_, out_names_;
    std::vector<const char*> in_cstr_, out_cstr_;
    std::vector<Ort::Value> in_vals_[2], out_vals_[2];

    std::vector<float> win_, inv_env_;
    std::vector<float> c_hist_ = std::vector<float>(kPadLeft, 0.f);
    std::vector<float> ola_ = std::vector<float>(kNfft, 0.f);
    Fft fft_;

    std::vector<float> x_in_, x_apply_, rope_cos_, rope_sin_, delta_;
    std::vector<std::vector<float>> conv_, ssm_[2], u_cur_, k_, v_, valid_, k_cur_, v_cur_;
    std::vector<int> conv_cols_, w_past_, bh_, head_dim_, slot_;
    std::vector<double> inv_freq_;
    int layers_ = 0, attn_ = 0, half_hd_ = 0, parity_ = 0;
    uint64_t frame_pos_ = 0;

    float xq_[kLookahead + 1][kSpec] = {};
    int xq_head_ = 0, xq_len_ = 0;

    std::vector<double> step_ms_;
};

// Fades the model's own delta out below a dBFS floor and back in above it,
// worker-thread only. Fast attack (speech returning must not get clipped),
// slow release (a rising hallucination must not reopen the gate it caused).
class NoiseGate {
  public:
    NoiseGate() {
        auto envf = [](const char* name, float def) {
            const char* v = std::getenv(name);
            return v && *v ? std::strtof(v, nullptr) : def;
        };
        disabled_ = [] {
            const char* v = std::getenv("HARMOCHRONO_GATE");
            return v && std::atoi(v) == 0;
        }();
        floor_db_ = envf("HARMOCHRONO_GATE_DBFS", -38.f);
        range_db_ = std::max(1.f, envf("HARMOCHRONO_GATE_RANGE", 8.f));
        const float attack_ms = std::max(1.f, envf("HARMOCHRONO_GATE_ATTACK_MS", 20.f));
        const float release_ms = std::max(1.f, envf("HARMOCHRONO_GATE_RELEASE_MS", 150.f));
        attack_coef_ = std::exp(-10.f / attack_ms);    // per kHop (10 ms) frame
        release_coef_ = std::exp(-10.f / release_ms);
    }

    void reset() { gate_ = 0.f; }

    // Gate value as of the end of the last update() (the start point for this
    // frame's per-sample ramp, so two consecutive frames join with no step).
    float value() const { return gate_; }

    // frame: the kHop raw (dry) samples the model just stepped on. Returns the
    // smoothed 0..1 gate to apply to that same frame's delta.
    float update(const float* frame) {
        if (disabled_) return gate_ = 1.f;
        double sum = 0.0;
        for (int i = 0; i < kHop; ++i) sum += static_cast<double>(frame[i]) * frame[i];
        const auto rms = static_cast<float>(std::sqrt(sum / kHop));
        const float db = 20.f * std::log10(rms + 1e-9f);
        float target = std::clamp((db - floor_db_) / range_db_, 0.f, 1.f);
        target = target * target * (3.f - 2.f * target);  // smoothstep knee
        const float coef = target > gate_ ? attack_coef_ : release_coef_;
        gate_ = target + (gate_ - target) * coef;
        return gate_;
    }

  private:
    bool disabled_ = false;
    float floor_db_ = 0.f, range_db_ = 1.f, attack_coef_ = 0.f, release_coef_ = 0.f;
    float gate_ = 0.f;
};

// Audio-thread side plus the worker that drives Model. Single producer (run)
// and single consumer (worker) per ring; run() never blocks or allocates.
class Isolator {
  public:
    bool active = false;
    const LADSPA_Data* in = nullptr;
    LADSPA_Data* out = nullptr;
    const LADSPA_Data* level = nullptr;
    LADSPA_Data* latency = nullptr;
    const LADSPA_Data* buffer_frames = nullptr;
    Model model;

    Isolator() { sem_init(&sem_, 0, 0); }

    ~Isolator() {
        stop();
        sem_destroy(&sem_);
        if (std::getenv("HARMOCHRONO_STATS") && ready_ + late_)
            std::fprintf(stderr, "harmochrono: buffer=%d frames latency=%d samples, late %llu/%llu frames, %llu restarts\n",
                         used_buffer_, kAlgo + kHop * (1 + used_buffer_), static_cast<unsigned long long>(late_),
                         static_cast<unsigned long long>(ready_ + late_), static_cast<unsigned long long>(restarts_.load()));
    }

    // activate(): fresh state and a fresh worker (not called on the audio thread).
    void start() {
        stop();
        model.reset();
        gate_.reset();
        std::fill(std::begin(dry_), std::end(dry_), 0.f);
        for (auto& t : tag_) t.store(-1, std::memory_order_relaxed);
        in_written_.store(0, std::memory_order_relaxed);
        failed_.store(false, std::memory_order_relaxed);
        quit_.store(false, std::memory_order_relaxed);
        buffer_.store(0, std::memory_order_relaxed);  // chosen by the first process()
        pos_ = 0;
        gain_ = 0.f;
        cur_ = nullptr;
        worker_ = std::thread(&Isolator::work, this);
    }

    void stop() {
        if (!worker_.joinable()) return;
        quit_.store(true, std::memory_order_relaxed);
        sem_post(&sem_);
        worker_.join();
    }

    void process(unsigned long n) {
        int buffer = buffer_.load(std::memory_order_relaxed);
        const int asked = buffer_frames ? std::clamp(static_cast<int>(*buffer_frames), 0, kMaxBuffer) : 0;
        // A block delivers its frames in one burst; the burst's last frame must
        // also wait for the ones ahead of it: one host block of frames plus two
        // frames of jitter margin (two whole blocks doubled the latency of a
        // high-stability 8192-sample graph for no benefit).
        const int want = asked ? asked : std::clamp(static_cast<int>((n + kHop - 1) / kHop) + 2, 1, kMaxBuffer);
        if (buffer == 0 || (asked == 0 && want > buffer)) {
            buffer = want;
            buffer_.store(buffer, std::memory_order_relaxed);
        }
        used_buffer_ = buffer;
        const int64_t lat = latency_samples();
        if (latency) *latency = static_cast<LADSPA_Data>(lat);
        const float wet = level ? std::clamp(*level, 0.f, 100.f) / 100.f : 1.f;
        const bool failed = failed_.load(std::memory_order_relaxed);

        for (unsigned long i = 0; i < n; ++i) {
            const int64_t p = pos_ + static_cast<int64_t>(i);
            const int64_t f = p / kHop;
            const int fi = static_cast<int>(p % kHop);
            const float x = in[i];  // in may alias out
            dry_[p & (kDryRing - 1)] = x;
            in_[f % kRing][fi] = x;

            if (fi == 0) {  // output frame j starts: is its delta ready?
                const int64_t j = f - 1 - buffer;
                cur_ = nullptr;
                if (j >= 0 && !failed) {
                    const int s = static_cast<int>(j % kRing);
                    if (tag_[s].load(std::memory_order_acquire) == j) {
                        cur_ = out_[s];
                        ++ready_;
                    } else {
                        ++late_;
                    }
                }
            }
            // Before the stream reaches lat, (p - lat) masks onto slots not yet written (zeros).
            float y = dry_[(p - lat) & (kDryRing - 1)];
            if (cur_) {
                gain_ = std::min(1.f, gain_ + kRamp);
                y += wet * gain_ * cur_[fi];
            } else {
                gain_ = 0.f;
            }
            out[i] = std::clamp(y, -1.f, 1.f);

            if (fi == kHop - 1) {
                in_written_.store(f + 1, std::memory_order_release);
                sem_post(&sem_);
            }
        }
        pos_ += static_cast<int64_t>(n);
    }

  private:
    int latency_samples() const { return kAlgo + kHop * (1 + buffer_.load(std::memory_order_relaxed)); }

    void work() {
        pthread_setname_np(pthread_self(), "harmochrono");
        apply_sched();
        float c[kHop];
        int64_t k = 0;
        while (true) {
            while (sem_wait(&sem_) != 0 && errno == EINTR) {
            }
            if (quit_.load(std::memory_order_relaxed)) return;
            for (;;) {
                const int64_t w = in_written_.load(std::memory_order_acquire);
                if (k >= w) break;
                // Frames this far back are already past due; finishing them would only
                // keep the worker late. Restart the model on the newest frame.
                if (w - k > buffer_.load(std::memory_order_relaxed) + 3) {
                    model.reset();
                    k = w - 1;
                    restarts_.fetch_add(1, std::memory_order_relaxed);
                }
                std::memcpy(c, in_[k % kRing], sizeof(c));
                // Torn read (slot already reused): the lag check above restarts next pass.
                if (in_written_.load(std::memory_order_acquire) - k >= kRing) continue;
                const int s = static_cast<int>(k % kRing);
                if (!model.step(c, out_[s])) {
                    failed_.store(true, std::memory_order_relaxed);
                    return;
                }
                const float g0 = gate_.value();
                const float g1 = gate_.update(c);  // c is this frame's dry input
                for (int i = 0; i < kHop; ++i)
                    out_[s][i] *= g0 + (g1 - g0) * (static_cast<float>(i + 1) / kHop);
                tag_[s].store(k, std::memory_order_release);
                ++k;
            }
        }
    }

    std::atomic<int> buffer_{0};  // 0 until the first process() of an activation
    NoiseGate gate_;  // worker-thread only, no synchronization needed
    std::thread worker_;
    sem_t sem_;
    std::atomic<bool> quit_{false}, failed_{false};
    std::atomic<int64_t> in_written_{0};
    std::atomic<int64_t> tag_[kRing];
    std::atomic<uint64_t> restarts_{0};
    float in_[kRing][kHop] = {};
    float out_[kRing][kHop] = {};
    float dry_[kDryRing] = {};
    int used_buffer_ = 0;  // for HARMOCHRONO_STATS: the last buffer process() ran with
    const float* cur_ = nullptr;
    float gain_ = 0.f;
    int64_t pos_ = 0;
    uint64_t ready_ = 0, late_ = 0;
};

// ---- LADSPA glue ------------------------------------------------------------
LADSPA_Handle instantiate(const LADSPA_Descriptor*, unsigned long rate) {
    auto* p = new Isolator();
    const char* env = std::getenv("HARMOCHRONO_MODEL");
    const char* path = (env && *env) ? env : HC_DEFAULT_MODEL;
    if (rate != kRate)
        std::fprintf(stderr, "harmochrono: graph rate %lu, model needs 48000 (pass-through)\n", rate);
    else if (*path)
        p->active = p->model.load(path);
    else
        std::fprintf(stderr, "harmochrono: no model (set HARMOCHRONO_MODEL) (pass-through)\n");
    return p;
}

void connect_port(LADSPA_Handle h, unsigned long port, LADSPA_Data* loc) {
    auto* p = static_cast<Isolator*>(h);
    if (port == PORT_IN) p->in = loc;
    else if (port == PORT_OUT) p->out = loc;
    else if (port == PORT_LEVEL) p->level = loc;
    else if (port == PORT_LATENCY) p->latency = loc;
    else if (port == PORT_BUFFER) p->buffer_frames = loc;
}

void activate(LADSPA_Handle h) {
    auto* p = static_cast<Isolator*>(h);
    if (p->active) p->start();
}

void deactivate(LADSPA_Handle h) { static_cast<Isolator*>(h)->stop(); }

void run(LADSPA_Handle h, unsigned long n) {
    auto* p = static_cast<Isolator*>(h);
    if (p->active) {
        p->process(n);
        return;
    }
    if (p->latency) *p->latency = 0.f;
    if (p->out != p->in) std::memmove(p->out, p->in, n * sizeof(LADSPA_Data));
}

void cleanup(LADSPA_Handle h) { delete static_cast<Isolator*>(h); }

const LADSPA_PortDescriptor kPorts[NUM_PORTS] = {
    LADSPA_PORT_INPUT | LADSPA_PORT_AUDIO,
    LADSPA_PORT_OUTPUT | LADSPA_PORT_AUDIO,
    LADSPA_PORT_INPUT | LADSPA_PORT_CONTROL,
    LADSPA_PORT_OUTPUT | LADSPA_PORT_CONTROL,
    LADSPA_PORT_INPUT | LADSPA_PORT_CONTROL,
};
const char* const kPortNames[NUM_PORTS] = {"Input", "Output", "Suppression Level", "latency", "Buffer Frames"};
const LADSPA_PortRangeHint kHints[NUM_PORTS] = {
    {0, 0.f, 0.f},
    {0, 0.f, 0.f},
    {LADSPA_HINT_BOUNDED_BELOW | LADSPA_HINT_BOUNDED_ABOVE | LADSPA_HINT_DEFAULT_MAXIMUM, 0.f, 100.f},
    {0, 0.f, 0.f},
    {LADSPA_HINT_BOUNDED_BELOW | LADSPA_HINT_BOUNDED_ABOVE | LADSPA_HINT_INTEGER | LADSPA_HINT_DEFAULT_0,
     0.f, static_cast<float>(kMaxBuffer)},
};

const LADSPA_Descriptor kDescriptor = {
    4848,                                  // UniqueID
    "harmochrono_mono",                    // Label
    0,                                     // Properties
    "HarmoChrono Voice Isolator (mono)",  // Name
    "HarmoChrono Contributors",            // Maker
    "Apache-2.0 (weights: see WEIGHTS_LICENSE.md)",
    NUM_PORTS,
    kPorts,
    kPortNames,
    kHints,
    nullptr,  // ImplementationData
    instantiate,
    connect_port,
    activate,
    run,
    nullptr,  // run_adding
    nullptr,  // set_run_adding_gain
    deactivate,
    cleanup,
};

}  // namespace

extern "C" __attribute__((visibility("default"))) const LADSPA_Descriptor* ladspa_descriptor(unsigned long index) {
    return index == 0 ? &kDescriptor : nullptr;
}
