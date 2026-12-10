# NNSD Client — Neural Network Application Service

The C++ application-facing service for [NNSD v1.0.0](https://github.com/costab06/nnsd/tree/v1.0.0). Applications use named models and registered BusinessProblem definitions rather than engine network IDs, server assignments or matrix filenames.

Supports multi-output regression, binary and multiclass classification, independent testing, sequential validation-based hyperparameter search, batch prediction, continuation, model persistence and a browser administrative console.

## Build and run

Linux, C++20 compiler, CMake 3.18+, Git, network access for FetchContent, X11 development headers and a running Redis service are required. OpenSSL enables optional TLS. See CMakeLists.txt for pinned dependencies.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
chmod 600 build/tenants.json
NNSD_SERVER_HOSTS=127.0.0.1 NNSD_MOUNT_POINT="$HOME/nnsd-data" ./start.sh
```

Start Redis and the compatible engine first. The data mount must match the engine. The build initializes a local admin key if no tenant file exists; inspect `build/tenants.json` locally and use its key in the Authorization Bearer header. Replace it with a securely generated deployment credential before exposing the service. Existing tenant files are preserved on rebuild. Missing or invalid tenant configuration can enable open mode in the engine-facing client; do not expose the service without verifying authentication. Restrict network access and configure TLS as appropriate. The default HTTP port is 8080.

## Application integration

- [Application API and Python example](docs/application-api.md)
- [OpenAPI 3.1 specification](docs/application-openapi.json)
- [Architecture](ARCHITECTURE.md) and [engine protocol](PROTOCOL.md)

Training is asynchronous. Search budgets are dispatch limits, not hard deadlines. See the application API documentation for concurrency, persistence and recovery limitations.

## Acceptance

```sh
python3 validation/validate_client.py ../nnsd/build-release/nnsd build/nnsd_client --backend cpu --verify-backend
python3 validation/validate_client.py ../nnsd/build-release/nnsd build/nnsd_client --backend cuda --verify-backend
```

## License

Original project code: Apache License 2.0. Dependencies retain their respective licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
