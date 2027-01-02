#ifndef __SD_MODEL_KANDINSKY_S2V_OMNI_CUH__
#define __SD_MODEL_KANDINSKY_S2V_OMNI_CUH__
#include "common.cuh"
#include "runtime/kandinsky_s2v.h"
namespace KandinskyS2V::gpu {
    namespace omni {
        template <class T>
        __global__ void norm_kernel(T* y, const T* x, const T* w, const T* b, int d, float eps) {
            int i   = blockIdx.x * d;
            float a = 0, ss = 0;
            for (int j = threadIdx.x; j < d; j += 256) {
                float u = float(x[i + j]);
                a += u;
                ss += u * u;
            }
            float m = b ? reduce(a) / d : 0;
            float r = rsqrtf(fmaxf(reduce(ss) / d - m * m, 0.f) + eps);
            for (int j = threadIdx.x; j < d; j += 256) {
                float u  = (float(x[i + j]) - m) * r;
                y[i + j] = b ? T(u * float(w[j]) + float(b[j])) : T(float(T(u)) * float(w[j]));
            }
        }
        template <class T>
        __global__ void activation(T* x, int n, int mode, const T* gate = nullptr) {
            int i = blockIdx.x * 256 + threadIdx.x;
            if (i >= n)
                return;
            float v = float(x[i]);
            if (mode == 0)
                x[i] = T(.5f * v * (1.f + erff(.7071067812f * v)));
            if (mode == 1)
                x[i] = T(v / (1.f + expf(-1.702f * v)));
            if (mode == 2)
                x[i] = T(float(T(v / (1.f + expf(-v)))) * float(gate[i]));
        }
        template <class T>
        __global__ void embedding(T* x, const int* ids, const T* emb, const T* pos, int n, int d) {
            int i = blockIdx.x * 256 + threadIdx.x;
            if (i < n * d)
                x[i] = T(float(emb[ids[i / d] * d + i % d]) + (pos ? float(pos[i]) : 0.f));
        }
        template <class T>
        __global__ void split_heads(T* y, const T* x, int len, int heads, int kv, int dim, bool rotary) {
            int i = blockIdx.x * 256 + threadIdx.x;
            if (i >= len * heads * dim)
                return;
            int h = i / (dim * len), t = i / dim % len, j = i % dim;
            int u   = (t * kv + h / (heads / kv)) * dim + j;
            float v = float(x[u]);
            if (rotary) {
                float a = t * powf(1.e6f, -float(j % 64) / 64.f);
                float z = (j < 64 ? -1.f : 1.f) * float(x[u + (j < 64 ? 64 : -64)]);
                v       = float(T(v * float(T(cosf(a))))) + float(T(z * float(T(sinf(a)))));
            }
            y[i] = T(v);
        }
        template <class T>
        __global__ void merge(T* y, const T* x, int n, int heads, int dim) {
            int i = blockIdx.x * 256 + threadIdx.x;
            if (i < n * heads * dim)
                y[i] = x[((i / dim % heads) * n + i / (heads * dim)) * dim + i % dim];
        }
        template <class T>
        __global__ void window(T* y, const T* x, int len, int d, int step, int win) {
            int i = blockIdx.x * 256 + threadIdx.x;
            if (i >= len * d * 3)
                return;
            int t = i / (d * 3), c = i / 3 % d, src = t * step + i % 3 - 1;
            y[i] = (src >= 0 && src < len * step && src / win == t * step / win) ? x[src * d + c] : T(0.f);
        }
        __global__ void add_pos(bf* x, int len) {
            int i = blockIdx.x * 256 + threadIdx.x;
            if (i < len * 1280) {
                int j = i % 1280, t = i / 1280 % 100;
                float a = t * expf(-logf(10000.f) * (j % 640) / 639.f);
                x[i]    = bf(float(x[i]) + float(bf(j < 640 ? sinf(a) : cosf(a))));
            }
        }
        __global__ void pool(bf* y, const bf* x, int n) {
            int i = blockIdx.x * 256 + threadIdx.x;
            if (i < n) {
                int j = i / 1280 * 2560 + i % 1280;
                y[i]  = bf((float(x[j]) + float(x[j + 1280])) * .5f);
            }
        }
        __global__ void finish_linear(bf* out, const float* raw, const bf* bias, const bf* skip, int n, int d) {
            int i = blockDim.x * blockIdx.x + threadIdx.x;
            if (i < n) {
                bf v   = bf(raw[i] + float(bias[i % d]));
                out[i] = skip ? bf(float(skip[i]) + float(v)) : v;
            }
        }
        template <class T>
        struct Encoder : Weights<T> {
            using B = Buf<T>;
            using Weights<T>::get;
            B linear(B x, string key, int in, int out, bool bias = true, B skip = {}) {
                if constexpr (std::is_same<T, bf>::value) {
                    if (bias) {
                        int n = x.size / in;
                        check(x.size % in == 0 && (!skip.size || skip.size == size_t(n) * out), "shape " + key);
                        Buf<float> raw(n * out);
                        B result(n * out);
                        float one = 1, zero = 0;
                        auto wt = get(key + ".weight", size_t(in) * out);
                        check(cublasGemmEx(this->blas.h, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &one, wt.ptr(), CUDA_R_16BF, in, x.ptr(), CUDA_R_16BF, in, &zero, raw.ptr(), CUDA_R_32F, out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS, "linear");
                        finish_linear<<<blocks(raw.size), 256>>>(result.ptr(), raw.ptr(), get(key + ".bias", out).ptr(), skip.ptr(), int(raw.size), out);
                        return result;
                    }
                }
                return Weights<T>::linear(x, key, in, out, bias, skip);
            }
            B norm(B x, string k, int d, bool rms = false) {
                B y(x.size);
                norm_kernel<<<x.size / d, 256>>>(y.ptr(), x.ptr(), get(k + ".weight", d).ptr(), rms ? nullptr : get(k + ".bias", d).ptr(), d, rms ? 1.e-6f : 1.e-5f);
                return y;
            }
            B lookup(const vector<int>& ids, string k, string pos, int d) {
                Buf<int> tokens(ids.size());
                tokens.upload(ids.data());
                B y(ids.size() * d);
                auto emb = get(k);
                for (auto id : ids)
                    check(id >= 0 && size_t(id) < emb.size / d, "token outside vocabulary");
                embedding<<<blocks(y.size), 256>>>(y.ptr(), tokens.ptr(), emb.ptr(), pos.empty() ? nullptr : get(pos, ids.size() * d).ptr(), int(ids.size()), d);
                return y;
            }
            // Queries and keys have positions [0,n) for text. Omni audio attention restarts per window.
            B attend(B q, B k, B v, int heads, int kv, int dim, bool causal, bool rotary, int chunk) {
                int rows = q.size / (heads * dim);
                B out(q.size);
                for (int t = 0; t < rows; t += chunk) {
                    int n      = min(chunk, rows - t);
                    auto split = [&](B x, int count, bool rot) {
                        B y(n * heads * dim);
                        split_heads<<<blocks(y.size), 256>>>(y.ptr(), x.ptr() + t * count * dim, n, heads, count, dim, rot);
                        return y;
                    };
                    auto Q = split(q, heads, rotary), K = split(k, kv, rotary), V = split(v, kv, false);
                    Buf<float> scores(size_t(heads) * n * n);
                    B P(scores.size), Y(Q.size);
                    float s = 1.f / sqrtf(dim), zero = 0, one = 1;
                    constexpr auto dt = std::is_same<T, bf>::value ? CUDA_R_16BF : CUDA_R_32F;
                    check(cublasGemmStridedBatchedEx(this->blas.h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, dim, &s, K.ptr(), dt, dim, dim * n, Q.ptr(), dt, dim, dim * n, &zero, scores.ptr(), CUDA_R_32F, n, n * n, heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS, "QK");
                    softmax<<<n * heads, 256>>>(scores.ptr(), n, int(causal));
                    cast_data<<<blocks(P.size), 256>>>(P.ptr(), scores.ptr(), int(P.size), 1.f);
                    check(cublasGemmStridedBatchedEx(this->blas.h, CUBLAS_OP_N, CUBLAS_OP_N, dim, n, n, &one, V.ptr(), dt, dim, n * dim, P.ptr(), dt, n, n * n, &zero, Y.ptr(), dt, dim, dim * n, heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS, "PV");
                    merge<<<blocks(Y.size), 256>>>(out.ptr() + t * heads * dim, Y.ptr(), n, heads, dim);
                }
                return out;
            }
            B blocks_forward(B x, bool speech, CheckCancelled check_cancelled) {
                int d = speech ? 1280 : 768, heads = d / 64;
                for (int i = 0; i < (speech ? 32 : 12); i++) {
                    check_cancelled();
                    string b   = (speech ? "audio_tower.layers." : "text_model.encoder.layers.") + to_string(i) + ".";
                    auto a     = norm(x, b + (speech ? "self_attn_layer_norm" : "layer_norm1"), d);
                    string att = b + "self_attn.";
                    auto y     = attend(linear(a, att + "q_proj", d, d), linear(a, att + "k_proj", d, d, !speech), linear(a, att + "v_proj", d, d), heads, heads, 64, !speech, false, speech ? 100 : 77);
                    x          = linear(y, att + "out_proj", d, d, true, x);
                    a          = norm(x, b + (speech ? "final_layer_norm" : "layer_norm2"), d);
                    string ff  = speech ? b : b + "mlp.";
                    y          = linear(a, ff + "fc1", d, 4 * d);
                    activation<<<blocks(y.size), 256>>>(y.ptr(), int(y.size), speech ? 0 : 1);
                    x = linear(y, ff + "fc2", 4 * d, d, true, x);
                }
                return x;
            }
        };
        struct Thinker : Encoder<bf> {
            File file;

            explicit Thinker(const string& path)
                : file(path) {
                load_group("audio_tower.");
            }

            // The encoders run once in sequence. Keep at most one text layer
            // resident so the unquantized Omni checkpoint fits on smaller GPUs.
            void load_group(const string& prefix) {
                w.clear();
                for (const auto& d : file.all) {
                    if (d.name.compare(0, prefix.size(), prefix) != 0)
                        continue;
                    check(d.type == GGML_TYPE_BF16, d.name);
                    w.emplace(d.name, file.read<bf>(d));
                }
            }

            B audio(B mel, int len, CheckCancelled check_cancelled) {
                B x = mel;
                for (int layer = 1; layer <= 2; layer++) {
                    int d = layer == 1 ? 128 : 1280;
                    len /= layer;
                    B p(len * d * 3);
                    window<<<blocks(p.size), 256>>>(p.ptr(), x.ptr(), len, d, layer, 200);
                    x = linear(p, "audio_tower.conv" + to_string(layer), d * 3, 1280);
                    activation<<<blocks(x.size), 256>>>(x.ptr(), int(x.size), 0);
                }
                add_pos<<<blocks(x.size), 256>>>(x.ptr(), len);
                x = blocks_forward(x, true, check_cancelled);
                B pooled(x.size / 2);
                pool<<<blocks(pooled.size), 256>>>(pooled.ptr(), x.ptr(), int(pooled.size));
                return linear(norm(pooled, "audio_tower.ln_post", 1280), "audio_tower.proj", 1280, 3584);
            }
            B text(const vector<int>& ids, CheckCancelled check_cancelled) {
                load_group("model.embed_tokens.");
                B x = lookup(ids, "model.embed_tokens.weight", "", 3584);
                for (int i = 0; i < 28; i++) {
                    check_cancelled();
                    string b = "model.layers." + to_string(i) + ".", att = b + "self_attn.", ff = b + "mlp.";
                    load_group(b);
                    auto a    = norm(x, b + "input_layernorm", 3584, true);
                    auto y    = attend(linear(a, att + "q_proj", 3584, 3584), linear(a, att + "k_proj", 3584, 512), linear(a, att + "v_proj", 3584, 512), 28, 4, 128, true, true, int(ids.size()));
                    x         = linear(y, att + "o_proj", 3584, 3584, false, x);
                    a         = norm(x, b + "post_attention_layernorm", 3584, true);
                    auto u    = linear(a, ff + "up_proj", 3584, 18944, false);
                    auto gate = linear(a, ff + "gate_proj", 3584, 18944, false);
                    activation<<<blocks(gate.size), 256>>>(gate.ptr(), int(gate.size), 2, u.ptr());
                    x = linear(gate, ff + "down_proj", 18944, 3584, false, x);
                }
                load_group("model.norm.");
                return norm(x, "model.norm", 3584, true);
            }
        };
        struct Clip : Encoder<float> {
            Clip(string path) {
                File f(path);
                // Diffusers exports the text encoder without the CLIP wrapper.
                for (const auto& d : f.all) {
                    string name = d.name;
                    if (name.rfind("embeddings.", 0) == 0 || name.rfind("encoder.layers.", 0) == 0 || name.rfind("final_layer_norm.", 0) == 0)
                        name = "text_model." + name;
                    if (name.rfind("text_model.", 0) == 0 && d.type == GGML_TYPE_F32)
                        check(w.emplace(name, f.read<float>(d)).second, "duplicate CLIP tensor: " + name);
                }
            }
            B forward(const vector<int>& ids, CheckCancelled check_cancelled) {
                auto a = lookup(ids, "text_model.embeddings.token_embedding.weight", "text_model.embeddings.position_embedding.weight", 768);
                return norm(blocks_forward(a, false, check_cancelled), "text_model.final_layer_norm", 768);
            }
        };
    }
}
#endif  // __SD_MODEL_KANDINSKY_S2V_OMNI_CUH__
