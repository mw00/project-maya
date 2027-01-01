# Build a CPU image from source

There is no official container image. This example builds a CPU-only executable from
the checkout. Save the recipe as `Dockerfile` outside the repository. Use a temporary build context
containing only tracked files to keep local credentials and weights outside the image.

```dockerfile
FROM debian:bookworm-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends cmake g++ ninja-build
WORKDIR /src
COPY . .
RUN cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_MONOLITH=ON && cmake --build build --target maya-core

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/build/maya-core /usr/local/bin/maya-core
COPY NOTICE TRADEMARKS.md maya-core/LICENSE /usr/share/doc/maya-core/
ENTRYPOINT ["maya-core"]
CMD ["--version"]
```

```sh
context=$(mktemp -d)
git archive HEAD | tar -x -C "$context"
docker build -t maya-core:local -f /path/to/Dockerfile "$context"
docker run --rm maya-core:local --version
```

Remove the temporary build directory after use. For the browser application and signed backends, follow [setup](SETUP.md).
