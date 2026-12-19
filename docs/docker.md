# Docker

## Run CLI

```shell
docker run --rm -v /path/to/models:/models -v /path/to/output/:/output ghcr.io/leejet/stable-diffusion.cpp:master [args...]
# For example
# docker run --rm -v ./models:/models -v ./build:/output ghcr.io/leejet/stable-diffusion.cpp:master -m /models/sd-v1-4.ckpt -p "a lovely cat" -v -o /output/output.png
```

## Run server

```shell
docker run --rm --init -v /path/to/models:/models -v /path/to/output/:/output -p "1234:1234" --entrypoint "/sd-server" ghcr.io/leejet/stable-diffusion.cpp:master [args...]
# For example
# docker run --rm --init -v ./models:/models -v ./build:/output -p "1234:1234" --entrypoint "/sd-server" ghcr.io/leejet/stable-diffusion.cpp:master -m /models/sd-v1-4.ckpt -p "a lovely cat" -v -o /output/output.png
```

## Building using Docker

Initialize the submodules from the repository root before building. Docker copies
the local checkout, so its build context must include the submodule contents:

```shell
git submodule update --init --recursive
docker build -f docker/Dockerfile -t sd .
```

## Building variants using Docker

### CUDA (NVIDIA GPU):

```shell
docker build -f docker/Dockerfile.cuda -t sd-cuda .
```

Run the image on a host configured with NVIDIA Container Toolkit.

Useful `--build-arg`s for `docker/Dockerfile.cuda`:

* `CUDA_VERSION` (default `12.6.3`) - CUDA base image tag to build against.
* `CUDA_ARCHITECTURES` - target `CMAKE_CUDA_ARCHITECTURES` (e.g. `89` for
  RTX 4090, `110` for Jetson Thor / compute capability 11.0). Leave unset to
  use CMake's default architecture list.
* `GGML_CUDA_ENABLE_DYNAMIC_CPU_BACKENDS` (default `ON`) - builds a
  multi-variant, `dlopen`-dispatched CPU backend (`GGML_CPU_ALL_VARIANTS`) so
  one image runs across different host CPUs. Set to `OFF` for a
  `GGML_NATIVE=ON` build tuned for the exact build machine.
* `GGML_CUDA_FA_ALL_QUANTS` - set to `ON` to build flash-attention kernels for
  all K/V quantization combinations.

Example, for a native Jetson Thor build:

```shell
docker build -f docker/Dockerfile.cuda \
  --build-arg CUDA_VERSION=13.0.0 \
  --build-arg CUDA_ARCHITECTURES=110 \
  --build-arg GGML_CUDA_ENABLE_DYNAMIC_CPU_BACKENDS=OFF \
  -t sd-cuda .
```

`docker/Dockerfile.cuda` produces a minimal `FROM scratch` runtime image
(built in a `rootfs` stage that copies the binaries plus their `ldd`-resolved
shared library dependencies, skipping `libcuda.so*` since the NVIDIA
Container Toolkit injects the driver at run time). The frontend needs no
separate copy step: `sd-server` compiles the built single-file frontend
straight into the binary as a generated header, so it's already inside the
`sd-cli`/`sd-server` executables copied into the image.

Because of this, the image layout differs from the other `docker/Dockerfile*`
variants:

* Binaries live at `/opt/sd-cpp/bin/sd-cli` and `/opt/sd-cpp/bin/sd-server`
  (not `/sd-cli` / `/sd-server`), and there is no shell in the image.
* The default `ENTRYPOINT` is `/opt/sd-cpp/bin/sd-cli`; run the server with
  `--entrypoint /opt/sd-cpp/bin/sd-server`.
* The container runs as non-root `uid:gid 1000:1000` with `WORKDIR
  /home/sdcpp`, so files written to bind-mounted output directories are
  owned by that uid on the host.

```shell
# CLI
docker run --rm --gpus all \
  -v /path/to/models:/models -v /path/to/output/:/output \
  sd-cuda -m /models/sd-v1-4.ckpt -p "a lovely cat" -v -o /output/output.png

# Server
docker run --rm --gpus all \
  -v /path/to/models:/models \
  -p 1234:1234 \
  --entrypoint /opt/sd-cpp/bin/sd-server \
  sd-cuda -m /models/sd-v1-4.ckpt -l 0.0.0.0 --listen-port 1234
```

### Server with a prompt enhancer (Docker Compose)

The web UI can rewrite prompts through any OpenAI-compatible chat API, which
is strongly recommended for recent open models. `docker/compose.prompt-enhancer.yml`
starts `sd-server` together with a llama.cpp server in router mode, so the
enhancer model can be switched to match the diffusion model in use:

```shell
docker compose -f docker/compose.prompt-enhancer.yml up -d
```

Enhancer models are declared in `docker/llm-presets.ini`. Each section name is a
model ID; the router loads it on first request (and unloads the previous one,
since at most `LLM_MODELS_MAX` models stay loaded). Add a section per model,
with its own sampling settings; keys are `llama-server` long options without
the leading dashes, and the `[*]` section holds shared defaults. Restart the
`prompt-enhancer` service after editing the file. `curl http://<host>:47852/v1/models`
lists the available IDs.

Defaults target a Jetson Thor CUDA 13 build; override them with environment
variables (or a `--env-file`):

* `SD_IMAGE`, `SD_PORT` (default `47851`), `SD_MODELS_DIR` (default `../models`,
  relative to `docker/`, mounted read-only).
* `LLM_IMAGE`, `LLM_PORT` (default `47852`), `LLM_MODELS_DIR` (default
  `$HOME/models`, mounted at `/models`), `LLM_PRESETS` (default
  `./llm-presets.ini`), `LLM_MODELS_MAX` (default `1`).

Then, in the web UI at `http://<host>:47851`, open **Settings → Prompt
Enhancement**, set the base URL to `http://<host>:47852/v1`, and set **Model**
to a preset name such as `flux-3-image-klein-pup`. Change the model ID when you
switch diffusion models. The browser calls
this URL directly, so `<host>` must be reachable from the browser. No API key is
needed.

### Vulkan:

```shell
docker build -f docker/Dockerfile.vulkan -t sd .
```

### ROCm (AMD GPU):

Defining one or multiple targets with `--build-arg AMDGPU_TARGETS` is strongly recommended.
Building the image will otherwise likely fail or build for a target that does not fit your
hardware.

```shell
# Build for one target
docker build -f docker/Dockerfile.rocm --build-arg "AMDGPU_TARGETS=gfx1100" -t sd .
# Build for multiple targets
docker build -f docker/Dockerfile.rocm --build-arg "AMDGPU_TARGETS=gfx1030;gfx1100" -t sd .
```

## Run locally built image's CLI

```shell
docker run --rm -v /path/to/models:/models -v /path/to/output/:/output sd [args...]
# For example
# docker run --rm -v ./models:/models -v ./build:/output sd -m /models/sd-v1-4.ckpt -p "a lovely cat" -v -o /output/output.png
```

### ROCm (AMD GPU)

The user that executes this command needs to be in the `video` group and have read and write
access to `/dev/dri` and `/dev/kfd`.

`--device` and `--group-add` allow the container access to the GPU.

```shell
docker run --rm --device=/dev/dri --device=/dev/kfd --group-add video \
  -v /path/to/models:/models -v /path/to/output/:/output \
  sd [args...]
# For example
# docker run --rm --device=/dev/dri --device=/dev/kfd --group-add video \
#   -v ./models:/models -v ./build:/output \
#   sd -m /models/sd-v1-4.ckpt -v -o /output/output.png \
#   -p "a lovely cat"
```
