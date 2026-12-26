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
        # sd.cpp precompiles its BF16 shader and embeds the SPIR-V in the main library.
        shader="$2/src/core/vulkan/shaders/mul_mat_bf16_cm1_amd.spv"
        for file in "$shader" "$3"; do
            if ! LC_ALL=C grep -aFq 'SPV_KHR_bfloat16' "$file"; then
                echo "Missing native BF16 shader in $file" >&2
                exit 1
            fi
        done
        # ggml compiles on demand. Match the variant and native type in the same NUL-terminated recipe.
        if ! LC_ALL=C grep -azEq 'matmul_bf16_cm1 .*[[:space:]]FLOAT_TYPE=bfloat16_t[[:space:]]' "$4"; then
            echo "Missing native BF16 matmul recipe in $4" >&2
            exit 1
        fi
        ;;
    *)
        echo "Usage: $0 install GLSLC_PATH | check BUILD_DIR SD_LIBRARY GGML_VULKAN_LIBRARY" >&2
        exit 1
        ;;
esac
