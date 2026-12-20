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
        # A fallback-only build still loads BF16 weights and reports a successful build.
        shader="$2/ggml/src/ggml-vulkan/vulkan-shaders.spv/matmul_bf16_cm1.spv"
        for file in "$shader" "$3"; do
            if ! LC_ALL=C grep -aFq 'SPV_KHR_bfloat16' "$file"; then
                echo "Missing native BF16 shader in $file" >&2
                exit 1
            fi
        done
        ;;
    *)
        echo "Usage: $0 install GLSLC_PATH | check BUILD_DIR VULKAN_LIBRARY" >&2
        exit 1
        ;;
esac
