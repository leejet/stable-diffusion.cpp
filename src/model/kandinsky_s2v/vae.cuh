#ifndef __SD_MODEL_KANDINSKY_S2V_VAE_CUH__
#define __SD_MODEL_KANDINSKY_S2V_VAE_CUH__
#include "common.cuh"
namespace KandinskyS2V::gpu {
    namespace video {
        template <class T>
        struct Video {
            int t, h, w, c;
            Buf<T> data;
            int rows() const { return t * h * w; }
            T* ptr() const { return data.ptr(); }
        };
        template <class T>
        __global__ void group_partial(const T* in, float2* part, int n, int width) {
            int g   = blockIdx.y;
            float a = 0, b = 0;
            for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
                float x = float(in[(i / width * 32 + g) * width + i % width]);
                a += x;
                b += x * x;
            }
            a = reduce(a);
            b = reduce(b);
            if (!threadIdx.x)
                part[g * gridDim.x + blockIdx.x] = make_float2(a, b);
        }
        __global__ void finish(float2* part, float2* stats, int n, int count) {
            float a = 0, b = 0;
            for (int j = threadIdx.x; j < count; j += 256) {
                auto v = part[blockIdx.x * count + j];
                a += v.x;
                b += v.y;
            }
            a = reduce(a) / n;
            b = reduce(b) / n;
            if (!threadIdx.x)
                stats[blockIdx.x] = make_float2(a, rsqrtf(fmaxf(b - a * a, 0.f) + 1.e-6f));
        }
        template <class T>
        __global__ void apply_norm(T* y, const T* x, const T* scale, const T* shift, const float2* stats, int len, int width, bool silu) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < len) {
                int j   = i % width;
                auto p  = stats[j / (width / 32)];
                float v = float(T((float(x[i]) - p.x) * p.y * float(scale[j]) + float(shift[j])));
                y[i]    = T(silu ? v / (1 + expf(-v)) : v);
            }
        }
        // Pack a bounded number of output rows. Replicate padding, nearest upsampling
        // and temporal causality are resolved before the GEMM, without a padded video.
        template <class T>
        __global__ void pack(T* dst, const T* x, int offset, int count, int ih, int iw, int ic, int oh, int ow, int scale, int ts) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            int j = i / ic, p = offset + j / 27, k = j % 27;
            int t = p / (oh * ow), y = p / ow % oh, u = p % ow;
            int z = max(0, t * (scale < 0 ? ts : 1) + k / 9 - 2);
            y     = min((scale > 0 ? ih * 2 : ih) - 1, max(0, y * (scale < 0 ? 2 : 1) + k / 3 % 3 - 1));
            u     = min((scale > 0 ? iw * 2 : iw) - 1, max(0, u * (scale < 0 ? 2 : 1) + k % 3 - 1));
            if (scale > 0) {
                z = (z + ts - 1) / ts;
                y /= 2;
                u /= 2;
            }
            dst[i] = x[((z * ih + y) * iw + u) * ic + i % ic];
        }
        template <class T>
        struct Model : Weights<T> {
            using V = Video<T>;
            using Weights<T>::get;
            using Weights<T>::linear;
            Model(string path, bool enc) {
                File f(path);
                // A convolution's bias carries the output count even for flattened 5D weights.
                // Read biases first regardless of the tensor order in the checkpoint.
                stable_partition(f.all.begin(), f.all.end(), [](const auto& d) {
                    return d.name.size() >= 5 && d.name.compare(d.name.size() - 5, 5, ".bias") == 0;
                });
                for (auto& d : f.all) {
                    string k = d.name;
                    if (k.find(enc ? "encoder." : "decoder.") != 0 && k.find(enc ? "quant_conv." : "post_quant_conv.") != 0)
                        continue;
                    check(d.type == GGML_TYPE_F32, k);
                    auto x = f.read<float>(d);
                    Buf<T> v(x.size);
                    int volume = d.n_dims == 4 ? d.ne[0] * d.ne[1] * d.ne[2] : 1;
                    int in     = 1;
                    if (volume > 1) {
                        auto bias = get(k.substr(0, k.size() - 6) + "bias");
                        check(x.size % (volume * bias.size) == 0, "invalid convolution: " + k);
                        in = x.size / (volume * bias.size);
                    }
                    reorder<<<blocks(x.size), 256>>>(v.ptr(), x.ptr(), int(x.size), in, volume);
                    this->w[k] = v;
                }
            }
            V norm(V x, string b, bool activate = true) {
                check(x.c % 32 == 0 && x.data.size == size_t(x.rows()) * x.c, "shape " + b);
                int n = x.data.size / 32, parts = min((n + 255) / 256, 1024);
                Buf<float2> p(parts * 32), s(32);
                Buf<T> y(x.data.size);
                group_partial<<<dim3(parts, 32), 256>>>(x.ptr(), p.ptr(), n, x.c / 32);
                finish<<<32, 256>>>(p.ptr(), s.ptr(), n, parts);
                apply_norm<<<blocks(y.size), 256>>>(y.ptr(), x.ptr(), get(b + ".weight", x.c).ptr(), get(b + ".bias", x.c).ptr(), s.ptr(), int(y.size), x.c, activate);
                x.data = y;
                return x;
            }
            V conv(V x, string b, int scale = 0, int ts = 1, Buf<T> skip = {}) {
                auto bias   = get(b + ".bias");
                int oc      = bias.size;
                auto weight = get(b + ".weight");
                if (weight.size == size_t(oc) * x.c)
                    return {x.t, x.h, x.w, oc, linear(x.data, b, x.c, oc, true, skip)};
                check(weight.size == size_t(oc) * x.c * 27, b);
                int h    = scale > 0 ? x.h * 2 : scale < 0 ? x.h / 2
                                                           : x.h;
                int w    = scale > 0 ? x.w * 2 : scale < 0 ? x.w / 2
                                                           : x.w;
                int t    = scale > 0 ? (x.t - 1) * ts + 1 : scale < 0 ? (x.t - 1) / ts + 1
                                                                      : x.t;
                int rows = t * h * w, ic = x.c * 27, tile = min(rows, 16384);
                Buf<T> y(size_t(rows) * oc), tmp(size_t(tile) * ic);
                for (int i = 0; i < rows; i += tile) {
                    int n = min(tile, rows - i);
                    pack<<<blocks(n * ic), 256>>>(tmp.ptr(), x.ptr(), i, n * ic, x.h, x.w, x.c, h, w, scale, ts);
                    gemm(this->blas.h, y.ptr() + size_t(i) * oc, weight.ptr(), tmp.ptr(), oc, n, ic);
                }
                check(!skip.size || skip.size == y.size, "residual size");
                post<<<blocks(y.size), 256>>>(y.ptr(), bias.ptr(), skip.ptr(), int(y.size), oc);
                return {t, h, w, oc, y};
            }
            V res(V x, string b) {
                auto y = conv(norm(x, b + ".norm1"), b + ".conv1.conv");
                if (y.c != x.c)
                    x = conv(x, b + ".conv_shortcut.conv");
                return conv(norm(y, b + ".norm2"), b + ".conv2.conv", 0, 1, x.data);
            }
            V mid(V x, string b) {
                check(x.c == 512 && (x.h * x.w) % 512 == 0, "unexpected VAE attention dimensions");
                x          = res(x, b + ".resnets.0");
                string key = b + ".attentions.0.";
                auto a     = norm(x, key + "group_norm", false);
                auto q     = linear(a.data, key + "to_q", 512, 512);
                auto k     = linear(a.data, key + "to_k", 512, 512);
                auto v     = linear(a.data, key + "to_v", 512, 512);
                Buf<T> y(q.size), score(512 * x.rows());
                int area = x.h * x.w;
                // One head. Queries can attend to all pixels of this and earlier frames.
                for (int i = 0; i < x.rows(); i += 512) {
                    int keys = (i / area + 1) * area;
                    gemm(this->blas.h, score.ptr(), k.ptr(), q.ptr() + i * 512, keys, 512, 512, true, 1.f / sqrtf(512.f));
                    softmax<<<512, 256>>>(score.ptr(), keys);
                    gemm(this->blas.h, y.ptr() + i * 512, v.ptr(), score.ptr(), 512, 512, keys, false);
                }
                x.data = linear(y, key + "to_out.0", 512, 512, true, x.data);
                return res(x, b + ".resnets.1");
            }
            V encode(V x) {
                x = conv(x, "encoder.conv_in.conv");
                for (int i = 0; i < 4; i++) {
                    auto b = "encoder.down_blocks." + to_string(i);
                    for (int j = 0; j < 2; j++)
                        x = res(x, b + ".resnets." + to_string(j));
                    if (i < 3)
                        x = conv(x, b + ".downsamplers.0.conv.conv", -1, i ? 2 : 1);
                }
                x = mid(x, "encoder.mid_block");
                return conv(conv(norm(x, "encoder.conv_norm_out"), "encoder.conv_out.conv"), "quant_conv");
            }
            V decode(V x) {
                x = conv(conv(x, "post_quant_conv"), "decoder.conv_in.conv");
                x = mid(x, "decoder.mid_block");
                for (int i = 0; i < 4; i++) {
                    auto b = "decoder.up_blocks." + to_string(i);
                    for (int j = 0; j < 3; j++)
                        x = res(x, b + ".resnets." + to_string(j));
                    if (i < 3)
                        x = conv(x, b + ".upsamplers.0.conv.conv", 1, i ? 2 : 1);
                }
                return conv(norm(x, "decoder.conv_norm_out"), "decoder.conv_out.conv");
            }
        };
    }
}
#endif  // __SD_MODEL_KANDINSKY_S2V_VAE_CUH__
