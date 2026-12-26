#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
    install)
        # Ubuntu 24.04's glslc cannot compile GL_EXT_bfloat16.
        version=1.4.328.1
        sha256=241e75b56c91c0d210ed07a7c638ec05a3e5b0e4c66ba9f0ba0f102d823ad6bf
        dir=$(mktemp -d)
        trap 'rm -rf -- "$dir"' EXIT
        curl -fsSL --retry 3 "https://sdk.lunarg.com/sdk/download/$version/linux/vulkansdk-linux-x86_64-$version.tar.xz" -o "$dir/sdk.tar.xz"
        echo "$sha256  $dir/sdk.tar.xz" | sha256sum --check
        tar -xJf "$dir/sdk.tar.xz" -C "$dir" --no-same-owner "$version/x86_64/bin/glslc"
        install -Dm755 "$dir/$version/x86_64/bin/glslc" "$2"
        "$2" --version
        ;;
    check)
        # ggml embeds GLSL shader sources and compiles them on demand with its
        # bundled shaderc, so there is no build-time matmul_bf16_cm1.spv to
        # probe. Verify the native BF16 variant was generated and embedded in
        # the ggml library, and that sd.cpp's own BF16 shader (compiled with
        # glslc) is not the zero stub emitted when GL_EXT_bfloat16 is
        # unavailable. A fallback-only build still loads BF16 weights and
        # reports a successful build.
        header="$2/ggml/src/ggml-vulkan/ggml-vulkan-shaders.hpp"
        if ! LC_ALL=C grep -aFq 'matmul_bf16_cm1_data' "$header"; then
            echo "Missing native BF16 shader in $header" >&2
            exit 1
        fi
        if ! LC_ALL=C grep -aFq 'matmul_bf16_cm1' "$3"; then
            echo "Missing native BF16 shader in $3" >&2
            exit 1
        fi
        sd_shader="$2/src/core/vulkan/shaders/mul_mat_bf16_cm1_amd.h"
        if [ ! -f "$sd_shader" ] || LC_ALL=C grep -aFq 'mul_mat_bf16_cm1_amd[] = {0};' "$sd_shader"; then
            echo "Missing native BF16 shader in $sd_shader" >&2
            exit 1
        fi
        ;;
    *)
        echo "Usage: $0 install GLSLC_PATH | check BUILD_DIR VULKAN_LIBRARY" >&2
        exit 1
        ;;
esac
