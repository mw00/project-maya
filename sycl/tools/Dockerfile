# sycl/tools/Dockerfile - the development image of the SYCL port: oneAPI (icpx, Level Zero for Xe2) plus SYCLomatic
# (dpct), the tool sycl/tools/migrate.sh runs. Only the migration needs it: the port itself builds with any oneAPI
# 2026.x install.
#
#   docker build -t maya-sycl-dev:latest sycl/tools
#
# The base is the llama.cpp SYCL image Strata's port builds on (the same oneAPI compiler line); dpct comes from Intel's
# oneAPI apt repository, which that image already lists.
FROM ghcr.io/snailium/llama.cpp-sycl-intel-b70/llama-sycl-b70:stable
RUN apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
      intel-oneapi-dpcpp-ct ninja-build \
    && rm -rf /var/lib/apt/lists/*
# the persistent JIT cache segfaults on Xe2 (Battlemage): off in every container started from this image
ENV SYCL_CACHE_PERSISTENT=0 ZES_ENABLE_SYSMAN=1
ENTRYPOINT ["/bin/bash", "-c"]
